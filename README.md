# PCA Works

A collection of three mini-projects that apply **Principal Component Analysis** to modern LLM problems: model compression, benchmark imputation, and embedding-space RAG.

---

## Projects

### 1. `llm_pruning/` — ESPACE: Activation-Space LLM Pruning

Implementation of **ESPACE** (Eigen Static Principal Activation Component Estimation), a training-free LLM compression method from NeurIPS 2024 (Sakr & Khailany, NVIDIA Research).

**Idea:** Replace each `nn.Linear` layer with a compressed version that first projects activations into a low-rank PCA subspace before computing the output. The subspace is calibrated from data with no backward pass.

```
Forward (original):  y = x W^T
Forward (ESPACE):    y = (x P) W_proj^T    where P = top-L eigenvectors of C_X
```

**Files**

| File | Purpose |
|------|---------|
| [espace.py](llm_pruning/espace.py) | Core: `ESPACELinear` layer + `ESPACECalibrator` |
| [run_espace.py](llm_pruning/run_espace.py) | CLI: load model, calibrate, compress, save |
| [load_espace.py](llm_pruning/load_espace.py) | Reload a saved compressed checkpoint |
| [espace_pruning.ipynb](llm_pruning/espace_pruning.ipynb) | Interactive walkthrough |
| [espace_output/](llm_pruning/espace_output/) | Saved checkpoint + stats for Qwen3-0.6B |

**Usage**

```bash
# Compress Qwen3-0.6B retaining 90% activation energy per layer
python llm_pruning/run_espace.py --model Qwen/Qwen3-0.6B --min-variance 0.9

# Stricter (less compression, better quality)
python llm_pruning/run_espace.py --model Qwen/Qwen3-0.6B --min-variance 0.95

# Reload
from load_espace import load_espace_model
model = load_espace_model("./espace_output/espace_model.pt")
```

**Result on Qwen3-0.6B** (97% variance target, 500 calibration samples)

| Stat | Value |
|------|-------|
| Original parameters | 596 M |
| Inference elements after | 535 M |
| Overall compression | **10.2%** |
| Layers compressed | 104 / ~112 |
| Calibration dataset | `microsoft/orca-math-word-problems-200k` |

Projection variants supported: `mse`, `nmse`, `go_mse` (Theorem 4), `go_nmse`.

---

### 2. `missing_data/` — PCA Benchmark Imputation for LLMs

LLMs are rarely evaluated on every benchmark. This project uses **iterative EM-PCA** to recover missing benchmark scores and predict how a model would perform on benchmarks it was never tested on.

**Method (PCAI framework, Nguyen et al. arXiv:2205.15150)**

1. Build a `models × benchmarks` matrix from the HF Open LLM Leaderboard (many NaNs).
2. Partition benchmarks into fully-observed **F** and missing **M**.
3. PCA-reduce **F** → low-dim representation **R** (no imputation bias).
4. Run EM-PCA on `[R, M]` until convergence — only missing entries are updated each iteration.
5. Select the number of components k via masked cross-validation (hide 20% of observed scores).

**Notebook:** [pca_benchmark_imputation.ipynb](missing_data/pca_benchmark_imputation.ipynb)

**Dataset:** 4,576 models from the HF Open LLM Leaderboard v2 — benchmarks: IFEval, BBH, MATH Lvl5, GPQA, MuSR, MMLU-Pro.

**Results**

| Metric | Value |
|--------|-------|
| Best k (CV) | 1 |
| Hold-out RMSE | 0.089 |
| Pearson r | 0.851 |
| Column-mean baseline RMSE | 0.128 |

**Generated outputs**

| File | Description |
|------|-------------|
| [benchmark_matrix_imputed.csv](missing_data/benchmark_matrix_imputed.csv) | Fully imputed 4576 × 6 matrix |
| [benchmark_matrix_raw.csv](missing_data/benchmark_matrix_raw.csv) | Original matrix (with NaNs) |
| [pca_scores.csv](missing_data/pca_scores.csv) | PC coordinates per model |
| [pca_loadings.csv](missing_data/pca_loadings.csv) | Benchmark loadings on each PC |
| [cv_results.csv](missing_data/cv_results.csv) | RMSE per k from cross-validation |

---

### 3. `rag/` — PCA-Compressed RAG Pipeline

Applies PCA dimensionality reduction to embedding vectors in a retrieval-augmented generation (RAG) pipeline, trading off vector size against retrieval quality.

**Two notebooks**

**[wikipedia_embeddings_pca.ipynb](rag/wikipedia_embeddings_pca.ipynb)** — PCA calibration

Embeds 2,048 Spanish Wikipedia articles with `Qwen/Qwen3-Embedding-0.6B` (dim = 1024) and fits a full PCA. Saves the principal axes, mean vector, and explained variance for use in the RAG pipeline.

| Components needed for | Count |
|----------------------|-------|
| 80% variance | 177 |
| 90% variance | 291 |
| 95% variance | 411 |
| 99% variance | 665 |

**[pca_rag_pipeline.ipynb](rag/pca_rag_pipeline.ipynb)** — RAG sweep

Embeds 500 SQuAD v1 passages with Qwen3-Embedding-0.6B, projects to k dimensions using the Wikipedia PCA, stores in ChromaDB, and evaluates Hit@5 and MRR@5 across k ∈ {32, 64, 128, 256, 512, 1024}.

| k | Cum. Variance | Hit@5 | MRR@5 | Speedup |
|---|--------------|-------|-------|---------|
| 32 | 40.3% | 84.6% | 0.734 | 1.38× |
| 64 | 55.6% | 93.4% | 0.851 | 1.28× |
| 128 | 72.6% | 96.3% | 0.907 | 1.28× |
| **256** | **87.7%** | **98.1%** | **0.929** | **1.19×** |
| 512 | 97.3% | 98.1% | 0.940 | 0.49× |
| 1024 | 100.0% | 98.4% | 0.945 | 1.00× (baseline) |

**Sweet spot:** k = 256 — 4× fewer dimensions, <0.4 pp drop in Hit@5.

---

## Structure

```
PCA_works/
├── llm_pruning/
│   ├── espace.py              # ESPACELinear + ESPACECalibrator
│   ├── run_espace.py          # Compression CLI
│   ├── load_espace.py         # Checkpoint loader
│   ├── espace_pruning.ipynb
│   └── espace_output/         # Qwen3-0.6B compressed checkpoint
├── missing_data/
│   ├── pca_benchmark_imputation.ipynb
│   ├── hf_leaderboard_v{1,2}.csv
│   ├── benchmark_matrix_{raw,imputed}.csv
│   └── *.png                  # convergence, CV curve, scree, latent space, ...
└── rag/
    ├── wikipedia_embeddings_pca.ipynb   # PCA calibration on ES Wikipedia
    ├── pca_rag_pipeline.ipynb           # RAG sweep k ∈ {32…1024}
    ├── qwen3_rag_pipeline.ipynb         # Baseline RAG (no PCA)
    ├── pca_*.npy                        # Saved PCA artifacts
    └── {pca_rag,rag}_chromadb/          # Persisted ChromaDB stores
```

## Dependencies

```
torch transformers datasets sentence-transformers
scikit-learn numpy pandas matplotlib seaborn
chromadb joblib tqdm
```
