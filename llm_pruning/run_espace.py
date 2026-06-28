"""
Run ESPACE compression on any HuggingFace causal-LM.

Steps:
  1. Load model + tokenizer
  2. Load 1000 calibration samples from microsoft/orca-math-word-problems-200k
  3. Run forward passes to collect per-layer activation auto-correlation matrices
  4. Compute projection matrices (top-L eigenvectors of each layer's C_X)
  5. Replace nn.Linear → ESPACELinear (pre-multiplied weights)
  6. Save the compressed model

Usage:
    python run_espace.py [--model MODEL] [--min-variance 0.9] [--variant go_mse] \
                         [--n-samples 1000] [--output-dir ./espace_output]

Example (default: retain 90%% activation energy per layer):
    python run_espace.py --model Qwen/Qwen3-0.6B

Example (stricter: retain 95%% — less compression, better quality):
    python run_espace.py --model Qwen/Qwen3-0.6B --min-variance 0.95
"""

import argparse
import json
import logging
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

# Make sure the module is importable from the same folder
sys.path.insert(0, str(Path(__file__).parent))
from espace import ESPACECalibrator, ESPACELinear, compute_rank, layer_compression

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_calibration_texts(
    n_samples: int = 1000,
    n_test: int = 2,
    seed: int = 42,
    tokenizer=None,
):
    """
    Sample `n_samples` calibration Q+A pairs and `n_test` held-out test pairs from
    microsoft/orca-math-word-problems-200k.  The calibration and test sets are disjoint
    by construction (the test indices are drawn from the complement of the calibration
    indices).

    If a tokenizer is provided, calibration texts are formatted as full chat
    conversations using the model's chat template.  This is critical: calibrating on
    raw text when inference uses a chat template leads to a distribution mismatch —
    the projection matrices P miss chat-template-specific activation directions, causing
    quality collapse even at moderate compression rates.

    Returns:
        calib_texts : list[str]  — formatted texts for calibration forward passes
        test_samples: list[dict] — held-out {"question": ..., "answer": ...} dicts
    """
    logger.info(
        f"Loading {n_samples} calibration + {n_test} test samples from "
        "microsoft/orca-math-word-problems-200k …"
    )
    ds = load_dataset("microsoft/orca-math-word-problems-200k", split="train")
    all_indices = list(range(len(ds)))

    rng = random.Random(seed)
    calib_indices = set(rng.sample(all_indices, min(n_samples, len(ds))))

    # Test samples come from the complement — guaranteed not in calibration set.
    held_out = [i for i in all_indices if i not in calib_indices]
    rng2 = random.Random(seed + 1)
    test_indices = rng2.sample(held_out, min(n_test, len(held_out)))
    test_samples = [{"question": ds[i]["question"], "answer": ds[i].get("answer", "")}
                    for i in test_indices]

    def _format(q: str, a: str) -> str:
        messages = [
            {"role": "user", "content": q},
            {"role": "assistant", "content": a},
        ]
        if tokenizer is not None:
            try:
                return tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=False,
                    enable_thinking=False,
                )
            except TypeError:
                try:
                    return tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=False,
                    )
                except Exception:
                    pass
        return f"{q}\n{a}"

    calib_texts = [_format(ds[i]["question"], ds[i].get("answer", ""))
                   for i in calib_indices]

    logger.info(
        f"  Calibration: {len(calib_texts)} samples. "
        f"First: «{calib_texts[0][:80]}»"
    )
    logger.info(f"  Test: {len(test_samples)} held-out samples (not in calibration set).")
    return calib_texts, test_samples


# ---------------------------------------------------------------------------
# Calibration pass
# ---------------------------------------------------------------------------

def calibrate(
    model: torch.nn.Module,
    tokenizer,
    texts: list[str],
    batch_size: int,
    max_length: int,
    skip_names: list[str],
) -> ESPACECalibrator:
    """
    Run forward-only passes over calibration texts and collect activation
    auto-correlation statistics in every nn.Linear layer.
    """
    calibrator = ESPACECalibrator(model, skip_module_names=skip_names)
    calibrator.register_hooks()

    n_batches = (len(texts) + batch_size - 1) // batch_size
    logger.info(f"Running {n_batches} calibration batches (batch_size={batch_size}) …")

    model.eval()
    with torch.no_grad():
        for batch_idx in range(n_batches):
            start = batch_idx * batch_size
            batch_texts = texts[start : start + batch_size]

            tokens = tokenizer(
                batch_texts,
                return_tensors="pt",
                truncation=True,
                max_length=max_length,
                padding=True,
            )
            # Move to the device of the model's first parameter
            dev = next(model.parameters()).device
            input_ids = tokens["input_ids"].to(dev)
            attn_mask = tokens["attention_mask"].to(dev)

            calibrator.set_attention_mask(attn_mask)
            model(input_ids=input_ids, attention_mask=attn_mask)
            calibrator.set_attention_mask(None)

            if (batch_idx + 1) % 50 == 0 or batch_idx == n_batches - 1:
                logger.info(f"  Calibration: {batch_idx + 1}/{n_batches} batches done")

    calibrator.remove_hooks()
    logger.info("Calibration complete.")
    return calibrator


# ---------------------------------------------------------------------------
# Parameter counting helpers
# ---------------------------------------------------------------------------

def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def count_buffers(model: torch.nn.Module) -> int:
    """ESPACELinear stores P and W_proj as buffers, not parameters."""
    return sum(b.numel() for b in model.buffers())


def count_inference_elements(model: torch.nn.Module) -> int:
    """
    Total elements accessed at inference (parameters + ESPACE buffers).
    Matches how the paper counts inference compression rate.
    """
    return count_params(model) + count_buffers(model)


# ---------------------------------------------------------------------------
# Skip heuristics
# ---------------------------------------------------------------------------

def default_skip_names(model: torch.nn.Module) -> list[str]:
    """
    Layers that must not be compressed:
      - lm_head / vocab projection: compressing this directly corrupts output
        token probabilities and causes catastrophically degenerate generation.
      - Very small layers (min dim < 128): negligible or negative compression.
    """
    # Names commonly used for the vocabulary projection across architectures.
    VOCAB_PROJ_NAMES = {"lm_head", "embed_out", "output", "head"}

    skip = []
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            K, N = module.in_features, module.out_features
            leaf = name.split(".")[-1]
            if leaf in VOCAB_PROJ_NAMES or name in VOCAB_PROJ_NAMES:
                skip.append(name)
                logger.debug(f"  Pre-skip {name} ({K}×{N}): vocab projection")
            elif min(K, N) < 128:
                skip.append(name)
                logger.debug(f"  Pre-skip {name} ({K}×{N}): too small")
    return skip


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------

def save_compressed_model(
    model: torch.nn.Module,
    tokenizer,
    stats: dict,
    original_params: int,
    args: argparse.Namespace,
) -> Path:
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # --- checkpoint (full state-dict including ESPACELinear buffers) ---
    ckpt_path = out / "espace_model.pt"
    torch.save(
        {
            "model_name": args.model,
            "min_variance": args.min_variance,
            "projection_variant": args.variant,
            "n_calibration_samples": args.n_samples,
            "layer_stats": stats,
            "state_dict": model.state_dict(),
        },
        ckpt_path,
    )
    logger.info(f"Checkpoint saved → {ckpt_path}")

    # --- human-readable stats JSON ---
    after_inf = count_inference_elements(model)
    info = {
        "model": args.model,
        "min_variance_target": args.min_variance,
        "projection_variant": args.variant,
        "n_calibration_samples": args.n_samples,
        "n_original_params": original_params,
        "n_compressed_inference_elements": after_inf,
        "overall_compression": 1.0 - after_inf / original_params,
        "n_layers_compressed": len(stats),
        "layers": {
            k: {kk: round(vv, 4) if isinstance(vv, float) else vv for kk, vv in v.items()}
            for k, v in stats.items()
        },
    }
    stats_path = out / "compression_stats.json"
    with open(stats_path, "w") as f:
        json.dump(info, f, indent=2)
    logger.info(f"Stats saved → {stats_path}")

    # --- tokenizer ---
    tokenizer.save_pretrained(str(out))
    logger.info(f"Tokenizer saved → {out}")

    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="ESPACE LLM compression",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--model", default="Qwen/Qwen3-0.6B",
        help="HuggingFace model id or local path.",
    )
    p.add_argument(
        "--min-variance", type=float, default=0.9,
        help=(
            "Minimum fraction of activation energy to retain per layer (e.g. 0.9 = 90%%). "
            "The smallest L such that top-L eigenvectors explain >= this fraction is chosen. "
            "Layers where the resulting L yields < 5%% compression are left unmodified."
        ),
    )
    p.add_argument(
        "--variant", default="go_mse",
        choices=["mse", "nmse", "go_mse", "go_nmse"],
        help=(
            "Projection matrix variant. "
            "mse: EVD(C_X); nmse: EVD(C_X_hat); "
            "go_mse: EVD(C_X@C_W + C_W@C_X) [Theorem 4, no backward pass]."
        ),
    )
    p.add_argument(
        "--min-rank-fraction", type=float, default=0.25,
        help=(
            "L >= min_rank_fraction * K for each layer. "
            "E.g. 0.25 means at most 75%% of input dims can be pruned. "
            "Layers where this floor makes compression <= 5%% are skipped."
        ),
    )
    p.add_argument("--n-samples", type=int, default=1000,
                   help="Number of calibration samples.")
    p.add_argument("--batch-size", type=int, default=4,
                   help="Batch size for calibration forward passes.")
    p.add_argument("--max-length", type=int, default=512,
                   help="Max token sequence length during calibration.")
    p.add_argument("--dtype", default="float16",
                   choices=["float32", "float16", "bfloat16"],
                   help="Model dtype. Use bfloat16 for Ampere+ GPUs.")
    p.add_argument("--output-dir", default="./espace_output",
                   help="Where to save the compressed model checkpoint.")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # --- reproducibility ---
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    dtype = {"float32": torch.float32,
             "float16": torch.float16,
             "bfloat16": torch.bfloat16}[args.dtype]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}  |  dtype: {dtype}")

    # --- load model ---
    logger.info(f"Loading model: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
        low_cpu_mem_usage=True,
    )

    original_params = count_params(model)
    logger.info(f"Original model parameters: {original_params:,}")

    # --- calibration data ---
    # Pass tokenizer so calibration texts are formatted with the chat template,
    # matching the inference distribution exactly.
    # Test samples are drawn from held-out indices not used in calibration.
    texts, test_samples = load_calibration_texts(
        n_samples=args.n_samples, seed=args.seed, tokenizer=tokenizer,
    )

    # --- decide which layers to skip ---
    skip_names = default_skip_names(model)
    if skip_names:
        logger.info(f"Skipping {len(skip_names)} small/embedding-adjacent layers.")

    # --- calibrate ---
    calibrator = calibrate(
        model, tokenizer, texts,
        batch_size=args.batch_size,
        max_length=args.max_length,
        skip_names=skip_names,
    )

    # --- compress ---
    logger.info(
        f"\nCompressing layers (min_variance={args.min_variance:.0%}, "
        f"variant={args.variant}, min_rank_fraction={args.min_rank_fraction:.0%}) …"
    )
    stats = calibrator.compress(
        min_variance=args.min_variance,
        variant=args.variant,
        min_rank_fraction=args.min_rank_fraction,
    )

    # --- report ---
    after_inf = count_inference_elements(model)
    overall = 1.0 - after_inf / original_params
    per_layer_rates = [v["compression"] for v in stats.values()]

    logger.info("\n" + "=" * 60)
    logger.info(f"  Layers compressed          : {len(stats)}")
    logger.info(f"  Original parameters        : {original_params:,}")
    logger.info(f"  Inference elements (after) : {after_inf:,}")
    logger.info(f"  Overall compression        : {overall:.1%}")
    if per_layer_rates:
        logger.info(
            f"  Per-layer compression      : avg={np.mean(per_layer_rates):.1%}  "
            f"min={min(per_layer_rates):.1%}  max={max(per_layer_rates):.1%}"
        )
    logger.info("=" * 60 + "\n")

    # --- quick generation test (held-out samples not seen during calibration) ---
    run_generation_test(model, tokenizer, test_samples=test_samples)

    # --- save ---
    out = save_compressed_model(model, tokenizer, stats, original_params, args)
    logger.info(f"\nDone. Compressed model saved to: {out}")
    logger.info("To reload, see load_espace.py")


# ---------------------------------------------------------------------------
# Generation smoke test
# ---------------------------------------------------------------------------

def run_generation_test(
    model: torch.nn.Module,
    tokenizer,
    test_samples: list,
    max_new_tokens: int = 2048,
) -> None:
    """
    Generate responses for held-out test samples and print question, reference
    answer, and the model's response.

    Args:
        test_samples: list of {"question": str, "answer": str} dicts drawn from
                      the dataset complement (indices not used during calibration).
    """
    # Filter out any samples with empty questions (rare but possible in dataset).
    valid = [s for s in test_samples if s.get("question", "").strip()]
    if not valid:
        logger.warning("No valid test samples available for generation test.")
        return

    sep = "=" * 70
    print(f"\n{sep}")
    print(f"  Generation smoke test  ({len(valid)} held-out dataset samples)")
    print(sep)

    device = next(model.parameters()).device
    model.eval()

    for i, sample in enumerate(valid, 1):
        question  = sample["question"].strip()
        reference = sample.get("answer", "").strip()

        try:
            messages = [{"role": "user", "content": question}]
            text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
                enable_thinking=False,
            )
        except (TypeError, Exception):
            text = question

        enc = tokenizer(text, return_tensors="pt")
        input_ids = enc["input_ids"].to(device)
        attn_mask  = enc["attention_mask"].to(device)
        prompt_len = input_ids.shape[1]

        with torch.no_grad():
            out = model.generate(
                input_ids,
                attention_mask=attn_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )

        n_new  = out.shape[1] - prompt_len
        response = tokenizer.decode(
            out[0][prompt_len:], skip_special_tokens=True
        ).strip()

        print(f"\n[{i}] QUESTION ({prompt_len} prompt tokens):")
        print(question)
        print(f"\n[{i}] REFERENCE:")
        print(reference)
        print(f"\n[{i}] MODEL ANSWER ({n_new} new tokens):")
        print(response if response else "(empty — model produced only EOS)")
        print()

    print(sep)


if __name__ == "__main__":
    main()
