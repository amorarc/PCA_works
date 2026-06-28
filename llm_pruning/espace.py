"""
ESPACE: Eigen Static Principal Activation Component Estimation
NeurIPS 2024 - Sakr & Khailany (NVIDIA Research)

Paper : https://arxiv.org/abs/2410.05437
GitHub: https://github.com/NVlabs/ESPACE

Core idea:
  Original GEMM:   Y = W^T X          (paper notation, W is K×N, X is K×M)
  ESPACE at train: Y ≈ W^T (P P^T X)  (P is K×L, static, pre-calibrated)
  ESPACE at infer: Y ≈ (P^T W)^T (P^T X)  precompute W_proj = P^T W (L×N)

In PyTorch (input is M×K, weight is N×K):
  Compressed forward: output = (x @ P) @ W_proj  [+ bias]
  where P: K×L  and  W_proj = P.T @ weight.T: L×N  are pre-stored.

Calibration follows the official NVlabs implementation:
  - Autocorrelation is computed per-batch as C_b = X_b^T X_b / M_b (bfloat16 matmul)
  - Final estimate is the mean across B batches: C = (1/B) Σ C_b
  - This gives each sequence equal weight, independent of sequence length/padding.
"""

import logging
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def compute_rank(K: int, N: int, target_compression: float) -> int:
    """
    Return largest power-of-2 rank L such that layer compression >= target.

    ESPACE layer compression = 1 - L*(K+N) / (K*N)
    Solving for L:  L <= K*N*(1-target) / (K+N)
    """
    max_L = K * N * (1.0 - target_compression) / (K + N)
    if max_L < 1.0:
        return 0
    L = 1
    while L * 2 <= max_L:
        L *= 2
    return L


def compute_rank_from_variance(eigenvalues: torch.Tensor, min_variance: float) -> int:
    """
    Return the smallest L such that the top-L eigenvalues account for at least
    `min_variance` fraction of the total eigenvalue magnitude.
    """
    abs_eig = eigenvalues.abs().float()
    total = abs_eig.sum()
    if total == 0:
        return len(eigenvalues)
    cumvar = torch.cumsum(abs_eig, dim=0) / total
    hits = (cumvar >= min_variance).nonzero(as_tuple=True)[0]
    if len(hits) == 0:
        return len(eigenvalues)
    return int(hits[0].item()) + 1


def layer_compression(K: int, N: int, L: int) -> float:
    """Actual ESPACE compression rate for given dimensions."""
    return 1.0 - L * (K + N) / (K * N)


# ---------------------------------------------------------------------------
# Compressed linear layer
# ---------------------------------------------------------------------------

class ESPACELinear(nn.Module):
    """
    nn.Linear replacement that uses ESPACE activation projection.

    Forward:
        z = x @ P        shape: (..., L)
        y = z @ W_proj   shape: (..., N)

    Buffers (not trained):
        P       : K × L  projection matrix (top-L eigenvectors as columns)
        W_proj  : L × N  pre-computed (P.T @ weight.T)
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        P: torch.Tensor,
        W_proj: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.register_buffer("P", P)           # K × L
        self.register_buffer("W_proj", W_proj) # L × N
        if bias is not None:
            self.bias = nn.Parameter(bias.clone())
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = (x @ self.P) @ self.W_proj
        if self.bias is not None:
            out = out + self.bias
        return out

    @classmethod
    def from_linear(cls, linear: nn.Linear, P: torch.Tensor) -> "ESPACELinear":
        """Build from an existing Linear and a calibrated projection matrix P (K×L)."""
        W = linear.weight.data.float()  # N × K
        P_f = P.float()                 # K × L
        W_proj = (P_f.T @ W.T).to(linear.weight.dtype)  # L × N
        P_stored = P_f.to(linear.weight.dtype)           # K × L

        bias = linear.bias.data if linear.bias is not None else None
        return cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            rank=P.shape[1],
            P=P_stored,
            W_proj=W_proj,
            bias=bias,
        )

    def extra_repr(self) -> str:
        rate = layer_compression(self.in_features, self.out_features, self.rank)
        return (
            f"in={self.in_features}, out={self.out_features}, "
            f"rank={self.rank}, compression={rate:.1%}"
        )


# ---------------------------------------------------------------------------
# Calibrator
# ---------------------------------------------------------------------------

class ESPACECalibrator:
    """
    Accumulates per-batch activation autocorrelation statistics via forward hooks,
    then computes projection matrices and replaces Linear layers in-place.

    Calibration follows the official NVlabs implementation:
      - Each batch contributes one normalised autocorrelation matrix C_b = X^T X / M_b
        computed in bfloat16, then accumulated in float32.
      - The final estimate is the mean over batches: C = (1/B) Σ C_b.
      - This gives each input sequence equal statistical weight.

    Supported projection variants (Section 3 of the paper):
        "mse"     – Theorem 1:    EVD of C_X
        "nmse"    – Corollary 2:  EVD of C_X with L2-normalised activations
        "go_mse"  – Theorem 4:    EVD of C_X @ C_W + C_W @ C_X  (recommended)
        "go_nmse" –               same but with normalised C_X
    """

    def __init__(self, model: nn.Module, skip_module_names: Optional[List[str]] = None):
        self.model = model
        self._skip = set(skip_module_names or [])
        self._hooks: list = []

        # Per-layer accumulators. Stored on the same device as the layer.
        # Each entry is the SUM of per-batch (X^T X / M_b) matrices.
        self._C:  Dict[str, torch.Tensor] = {}  # activation autocorrelation
        self._Cn: Dict[str, torch.Tensor] = {}  # L2-normalised activation autocorrelation
        self._B:  Dict[str, int] = {}           # batch count (for averaging)
        self._linears: Dict[str, nn.Linear] = {}

        # Optional attention mask: (batch, seq_len), 1=real token 0=pad.
        # Set before each forward pass to exclude padding from statistics.
        self._attention_mask: Optional[torch.Tensor] = None

    def set_attention_mask(self, mask: Optional[torch.Tensor]) -> None:
        self._attention_mask = mask

    # ------------------------------------------------------------------
    # Hook management
    # ------------------------------------------------------------------

    def register_hooks(self) -> None:
        for name, module in self.model.named_modules():
            if isinstance(module, nn.Linear) and name not in self._skip:
                self._linears[name] = module
                hook = module.register_forward_hook(self._make_hook(name))
                self._hooks.append(hook)
        logger.info(f"Registered hooks on {len(self._linears)} Linear layers.")

    def remove_hooks(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def _make_hook(self, name: str):
        def _hook(module: nn.Linear, inputs, output):
            x = inputs[0]
            with torch.no_grad():
                xf = x.reshape(-1, x.shape[-1])

                if self._attention_mask is not None:
                    keep = self._attention_mask.reshape(-1).bool()
                    xf = xf[keep]

                if xf.shape[0] == 0:
                    return

                M = xf.shape[0]
                K = xf.shape[1]
                dev = xf.device

                # Cast to bfloat16 for the matmul — matches official implementation.
                # This reduces memory and matches the precision used in training.
                xb = xf.to(torch.bfloat16)

                # Per-batch autocorrelation: C_b = X^T X / M  (result in float32)
                C_batch = (xb.T.float() @ xb.float()) / M

                # L2-normalised variant: nan_to_num handles zero-norm rows
                xn = torch.nan_to_num(xb / xb.norm(dim=-1, keepdim=True))
                Cn_batch = (xn.T.float() @ xn.float()) / M

                if name not in self._C:
                    self._C[name]  = torch.zeros(K, K, dtype=torch.float32, device=dev)
                    self._Cn[name] = torch.zeros(K, K, dtype=torch.float32, device=dev)
                    self._B[name]  = 0

                # Accumulate: final average = sum / B
                self._C[name]  += C_batch
                self._Cn[name] += Cn_batch
                self._B[name]  += 1

        return _hook

    # ------------------------------------------------------------------
    # Projection matrix computation
    # ------------------------------------------------------------------

    def _covariance(self, name: str, normalised: bool = False) -> torch.Tensor:
        """Return the mean per-batch autocorrelation (K×K, float32)."""
        C = self._Cn[name] if normalised else self._C[name]
        return C / self._B[name]

    def _compute_evd(self, name: str, variant: str, signed_sort: bool = False):
        """
        Compute eigenvalue decomposition for layer `name`.

        Args:
            signed_sort: if True sort by signed eigenvalue descending (positive first).
                         Use for go_mse/go_nmse to avoid including negative-eigenvalue
                         directions which increase output error. The official NVlabs
                         code ("eigen" mode) does this by default.
                         If False (default) sort by |eigenvalue| descending (paper
                         Appendix A.4 — valid when all eigenvalues are non-negative).

        Returns:
            eigenvalues  : 1-D tensor, sorted descending
            eigenvectors : K×K tensor, columns in matching order
        """
        assert name in self._C, f"No calibration data for layer '{name}'"

        if variant in ("mse", "nmse"):
            C = self._covariance(name, normalised=(variant == "nmse"))
        else:
            # go_mse / go_nmse: EVD of C_X @ C_W + C_W @ C_X  (Theorem 4)
            # C_W = W^T W / N  (K×K), computed directly from the weight matrix.
            CX = self._covariance(name, normalised=(variant == "go_nmse"))
            W  = self._linears[name].weight.data.float()  # N × K
            CW = (W.T @ W) / W.shape[0]                  # K × K
            C  = CX @ CW + CW @ CX

        try:
            ev, evec = torch.linalg.eigh(C)
            eigenvalues, eigenvectors = ev.float(), evec.float()
        except RuntimeError:
            _C = C.cpu().float().numpy()
            ev, evec = np.linalg.eigh(_C)
            eigenvalues  = torch.from_numpy(ev.astype(np.float32))
            eigenvectors = torch.from_numpy(np.ascontiguousarray(evec, dtype=np.float32))

        if signed_sort:
            # Positive eigenvalues first — matches official NVlabs "eigen" default.
            # For go_mse with limited calibration data, negative eigenvalues are
            # largely estimation noise; including them can increase output error.
            idx = eigenvalues.argsort(descending=True)
        else:
            # Absolute sort — correct when all eigenvalues are non-negative (mse/nmse).
            idx = eigenvalues.abs().argsort(descending=True)
        return eigenvalues[idx], eigenvectors[:, idx]

    def compute_projection(self, name: str, L: int, variant: str = "go_mse") -> torch.Tensor:
        """Return projection matrix P (K×L): top-L eigenvectors for `name`."""
        is_go = variant in ("go_mse", "go_nmse")
        _, eigenvectors = self._compute_evd(name, variant, signed_sort=is_go)
        return eigenvectors[:, :L].contiguous()

    # ------------------------------------------------------------------
    # In-place model compression
    # ------------------------------------------------------------------

    def compress(
        self,
        target_compression: float = 0.5,
        variant: str = "go_mse",
        min_compression: float = 0.05,
        min_variance: Optional[float] = None,
        min_rank: int = 32,
        min_rank_fraction: float = 0.0,
    ) -> Dict[str, dict]:
        """
        Replace all calibrated Linear layers with ESPACELinear.

        Rank selection — two modes:
          • min_variance (recommended): pick the smallest L such that the top-L
            eigenvalues of the projection matrix account for >= `min_variance`
            of the total eigenvalue magnitude — for go_mse this is the output
            error bound; for mse it is the activation energy fraction. Layers
            where that L yields < `min_compression` are left unchanged.
          • target_compression: pick the largest power-of-2 L that achieves
            >= `target_compression` per-layer compression.

        Args:
            target_compression:  used when min_variance is None (0 < x < 1).
            variant:             projection matrix variant (mse/nmse/go_mse/go_nmse).
            min_compression:     skip any layer whose actual compression < this.
            min_variance:        variance-explained threshold (e.g. 0.95).
            min_rank:            absolute floor on L.
            min_rank_fraction:   relative floor: L >= min_rank_fraction * K.

        Returns:
            dict mapping layer name → {K, N, L, compression, variance_explained?}
        """
        stats: Dict[str, dict] = {}

        for name, linear in self._linears.items():
            if name not in self._C:
                continue

            K = linear.in_features
            N = linear.out_features

            if min_variance is not None:
                is_go = variant in ("go_mse", "go_nmse")

                # Use signed sort for go_mse: positive eigenvalues first.
                # The go_mse matrix CX@CW+CW@CX is not PSD with limited calibration
                # data; large negative eigenvalues are estimation noise.  Including
                # them in P increases output error.  Official NVlabs code ("eigen"
                # default) uses signed sort to avoid this.
                eigenvalues_for_rank, eigenvectors = self._compute_evd(
                    name, variant, signed_sort=is_go
                )

                # For go_mse, only count positive eigenvalues toward the variance
                # budget — negative-eigenvalue directions are excluded from P.
                eig_for_variance = eigenvalues_for_rank.clamp(min=0) if is_go else eigenvalues_for_rank

                L = compute_rank_from_variance(eig_for_variance, min_variance)
                L = min(L, K)
                L = max(L, min_rank, int(min_rank_fraction * K))

                actual = layer_compression(K, N, L)
                if actual <= min_compression:
                    logger.debug(
                        f"  skip {name}: L={L} gives compression {actual:.1%}"
                        f" (need > {min_compression:.1%})"
                    )
                    continue

                pos_eig = eig_for_variance.float()
                total   = pos_eig.sum()
                var_exp = float(pos_eig[:L].sum() / total) if total > 0 else 1.0
                P = eigenvectors[:, :L].contiguous()

            else:
                L = compute_rank(K, N, target_compression)
                if L == 0:
                    logger.debug(f"  skip {name}: rank=0 (too small to compress)")
                    continue
                L = max(L, min_rank, int(min_rank_fraction * K))

                actual = layer_compression(K, N, L)
                if actual < min_compression:
                    logger.debug(
                        f"  skip {name}: compression {actual:.1%} < min {min_compression:.1%}"
                    )
                    continue

                P = self.compute_projection(name, L, variant)
                var_exp = None

            P = P.to(dtype=linear.weight.dtype, device=linear.weight.device)
            compressed = ESPACELinear.from_linear(linear, P)

            *path, attr = name.split(".")
            parent = self.model
            for p in path:
                parent = getattr(parent, p)
            setattr(parent, attr, compressed)

            entry = {"K": K, "N": N, "L": L, "compression": actual}
            if var_exp is not None:
                entry["variance_explained"] = var_exp
            stats[name] = entry

            log_msg = f"  {name}: ({K}×{N}) → L={L}  [{actual:.1%} compression"
            if var_exp is not None:
                log_msg += f", {var_exp:.1%} var explained"
            logger.info(log_msg + "]")

        return stats
