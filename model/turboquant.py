"""
TurboQuant KV Cache Compression for GwenBitNet.

Implements the TurboQuant algorithm (ICLR 2026, arXiv:2504.19874) for
compressing Key-Value caches during inference, achieving ~6x memory
reduction with near-zero accuracy loss.

Two-stage pipeline:
  Stage 1 (TurboQuantMSE): Random rotation + Lloyd-Max scalar quantization
  Stage 2 (QJL):           1-bit residual correction for unbiased inner products

Combined with BitNet b1.58 ternary weights, this enables extremely
memory-efficient LLM inference.

Reference: "TurboQuant: Online Vector Quantization with Near-optimal
            Distortion Rate" (Zandieh et al., ICLR 2026)
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor


# ---------------------------------------------------------------------------
# Lloyd-Max optimal centroids for post-rotation coordinates
# ---------------------------------------------------------------------------

def solve_lloyd_max(
    dim: int,
    bits: int,
    max_iter: int = 200,
    tol: float = 1e-10,
) -> Tensor:
    """Compute Lloyd-Max optimal quantizer centroids for N(0, 1/d) distribution.

    After random orthogonal rotation, each coordinate of a unit-norm vector
    is approximately N(0, 1/d). We find the optimal scalar quantizer centroids
    for this distribution using the Lloyd-Max algorithm.

    Args:
        dim: Vector dimension (determines variance = 1/d).
        bits: Number of bits per coordinate.
        max_iter: Maximum Lloyd-Max iterations.
        tol: Convergence tolerance.

    Returns:
        Tensor of shape (2^bits,) with optimal centroid values.
    """
    n_levels = 1 << bits
    sigma = 1.0 / math.sqrt(dim)

    # Gaussian PDF for N(0, sigma^2)
    inv_2sigma2 = 1.0 / (2.0 * sigma * sigma)
    norm_const = 1.0 / (sigma * math.sqrt(2.0 * math.pi))

    def pdf(x: float) -> float:
        return norm_const * math.exp(-x * x * inv_2sigma2)

    # Initialize centroids uniformly in [-3.5*sigma, 3.5*sigma]
    lo, hi = -3.5 * sigma, 3.5 * sigma
    centroids = [lo + (hi - lo) * (i + 0.5) / n_levels for i in range(n_levels)]

    # Numerical integration (simple trapezoidal)
    n_quad = 2000

    def integrate(fn, a: float, b: float) -> float:
        if b <= a:
            return 0.0
        dx = (b - a) / n_quad
        total = 0.5 * (fn(a) + fn(b))
        for k in range(1, n_quad):
            total += fn(a + k * dx)
        return total * dx

    for _ in range(max_iter):
        # Compute boundaries (midpoints between centroids)
        boundaries = [(centroids[i] + centroids[i + 1]) / 2.0 for i in range(n_levels - 1)]
        edges = [lo * 3.0] + boundaries + [hi * 3.0]

        # Update centroids: E[x | x in bin_i]
        new_centroids = []
        for i in range(n_levels):
            a, b = edges[i], edges[i + 1]
            num = integrate(lambda x: x * pdf(x), a, b)
            den = integrate(pdf, a, b)
            if den > 1e-15:
                new_centroids.append(num / den)
            else:
                new_centroids.append(centroids[i])

        max_shift = max(abs(new_centroids[i] - centroids[i]) for i in range(n_levels))
        centroids = new_centroids
        if max_shift < tol:
            break

    return torch.tensor(centroids, dtype=torch.float32)


# ---------------------------------------------------------------------------
# Random Orthogonal Rotation
# ---------------------------------------------------------------------------

class RandomRotation(nn.Module):
    """Fixed random orthogonal rotation matrix via QR decomposition.

    After rotation, coordinates of unit-norm vectors become approximately
    independent N(0, 1/d), enabling efficient scalar quantization.
    """

    def __init__(self, dim: int, seed: int = 42):
        super().__init__()
        self.dim = dim
        gen = torch.Generator().manual_seed(seed)
        random_matrix = torch.randn(dim, dim, generator=gen)
        Q, R = torch.linalg.qr(random_matrix)
        # Ensure proper rotation (det = +1)
        signs = torch.sign(torch.diag(R))
        Q = Q * signs.unsqueeze(0)
        self.register_buffer("rotation_matrix", Q)

    def forward(self, x: Tensor, inverse: bool = False) -> Tensor:
        """Apply rotation (or inverse rotation) to last dimension."""
        original_shape = x.shape
        x_flat = x.reshape(-1, self.dim)
        rot = self.rotation_matrix.to(x.dtype)
        if inverse:
            x_flat = x_flat @ rot.T
        else:
            x_flat = x_flat @ rot
        return x_flat.reshape(original_shape)


# ---------------------------------------------------------------------------
# TurboQuant MSE (Stage 1: PolarQuant-style scalar quantization)
# ---------------------------------------------------------------------------

class TurboQuantMSE(nn.Module):
    """MSE-optimal vector quantization via random rotation + Lloyd-Max.

    This is Stage 1 of TurboQuant. It quantizes each coordinate independently
    after a random orthogonal rotation, achieving near-optimal MSE distortion.

    Storage: b bits per coordinate → b*d bits per vector.
    MSE guarantee: D_mse <= sqrt(3/pi^2) * 4^(-b)
    """

    def __init__(self, dim: int, bits: int = 2, seed: int = 42):
        super().__init__()
        self.dim = dim
        self.bits = bits
        self.n_levels = 1 << bits
        self.rotation = RandomRotation(dim, seed)

        # Precompute Lloyd-Max centroids
        centroids = solve_lloyd_max(dim, bits)
        self.register_buffer("centroids", centroids)

    @torch.no_grad()
    def quantize(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Quantize vectors to centroid indices.

        Args:
            x: Input tensor of shape (..., dim).

        Returns:
            reconstructed: Dequantized approximation, same shape as x.
            norms: L2 norms of input vectors, shape (...,).
            indices: Quantization indices, shape (..., dim), dtype=uint8/int16.
        """
        # Normalize to unit sphere
        norms = torch.norm(x, p=2, dim=-1, keepdim=True)
        x_norm = x / (norms + 1e-8)

        # Rotate to make coordinates quasi-independent
        x_rotated = self.rotation(x_norm)

        # Scalar quantization: find nearest centroid per coordinate
        centroids = self.centroids.to(x_rotated.dtype)
        # Shape: (..., dim, 1) vs (n_levels,) → (..., dim, n_levels)
        diffs = (x_rotated.unsqueeze(-1) - centroids).abs()
        indices = diffs.argmin(dim=-1)  # (..., dim)

        # Dequantize
        x_rotated_q = centroids[indices]
        x_unrotated = self.rotation(x_rotated_q, inverse=True)
        reconstructed = x_unrotated * norms

        return reconstructed, norms.squeeze(-1), indices

    @torch.no_grad()
    def dequantize(self, indices: Tensor, norms: Tensor) -> Tensor:
        """Reconstruct vectors from indices and norms.

        Args:
            indices: Quantization indices, shape (..., dim).
            norms: L2 norms, shape (...,).

        Returns:
            Reconstructed vectors, shape (..., dim).
        """
        centroids = self.centroids.to(norms.dtype)
        x_rotated_q = centroids[indices]
        x_unrotated = self.rotation(x_rotated_q, inverse=True)
        return x_unrotated * norms.unsqueeze(-1)


# ---------------------------------------------------------------------------
# TurboQuant Prod (Stage 1 + Stage 2: MSE + QJL residual correction)
# ---------------------------------------------------------------------------

class TurboQuantProd(nn.Module):
    """Full TurboQuant with unbiased inner product estimation.

    Combines MSE quantization (b-1 bits) with 1-bit QJL residual correction,
    providing unbiased inner product estimates for attention computation.

    Storage: b*d + 16 bits per vector (indices + signs + residual norm).
    Inner product guarantee: E[<y, x_hat>] = <y, x> (unbiased)
    """

    def __init__(self, dim: int, bits: int = 3, seed: int = 42):
        super().__init__()
        self.dim = dim
        self.bits = bits
        self.mse_bits = max(bits - 1, 1)
        self.mse = TurboQuantMSE(dim, self.mse_bits, seed)

        # QJL random projection matrix
        gen = torch.Generator().manual_seed(seed + 10000)
        S = torch.randn(dim, dim, generator=gen)
        self.register_buffer("S", S)

    @torch.no_grad()
    def quantize(self, x: Tensor) -> dict[str, Tensor]:
        """Quantize with MSE + QJL residual correction.

        Args:
            x: Input tensor, shape (..., dim).

        Returns:
            Dictionary with compressed representation:
                - mse_indices: Quantization indices, shape (..., dim)
                - mse_norms: Vector norms, shape (...,)
                - qjl_signs: Sign bits of projected residual, shape (..., dim)
                - residual_norms: L2 norm of residuals, shape (...,)
        """
        x_mse, norms, indices = self.mse.quantize(x)

        # Compute residual
        residual = x.float() - x_mse.float()
        residual_norms = torch.norm(residual, p=2, dim=-1)

        # QJL: project residual and take signs
        S = self.S.to(x.device, x.dtype)
        projected = residual @ S.T
        qjl_signs = torch.sign(projected)
        # Replace zeros with +1 (rare, but for safety)
        qjl_signs[qjl_signs == 0] = 1.0

        return {
            "mse_indices": indices,
            "mse_norms": norms,
            "qjl_signs": qjl_signs,
            "residual_norms": residual_norms,
        }

    @torch.no_grad()
    def dequantize(self, compressed: dict[str, Tensor]) -> Tensor:
        """Reconstruct vectors from compressed representation.

        The reconstruction is unbiased for inner products:
        E[<y, dequantize(compress(x))>] = <y, x>
        """
        # Stage 1: MSE reconstruction
        x_mse = self.mse.dequantize(compressed["mse_indices"], compressed["mse_norms"])

        # Stage 2: QJL residual reconstruction
        S = self.S.to(x_mse.device, x_mse.dtype)
        scale = math.sqrt(math.pi / (2.0 * self.dim))
        r_norms = compressed["residual_norms"].unsqueeze(-1)
        qjl_signs = compressed["qjl_signs"].to(x_mse.dtype)
        x_qjl = scale * r_norms * (qjl_signs @ S)

        return x_mse + x_qjl


# ---------------------------------------------------------------------------
# KV Cache with TurboQuant compression
# ---------------------------------------------------------------------------

class TurboQuantKVCache(nn.Module):
    """KV Cache that compresses stored keys and values using TurboQuant.

    During generation, new KV pairs are quantized on-the-fly. Recent tokens
    are kept in full precision for best quality (sliding window approach).

    This is designed to integrate with GwenBitNetAttention.

    Args:
        head_dim: Dimension per attention head.
        bits: Total bits per coordinate (default: 4 → ~4x compression).
        use_qjl: Whether to use QJL residual correction (Stage 2).
                  True = unbiased inner products but slightly more variance.
                  False = MSE-only, often better for generation quality.
        keep_recent: Number of recent tokens to keep in full precision.
        seed: Random seed for reproducibility.
    """

    def __init__(
        self,
        head_dim: int,
        bits: int = 4,
        use_qjl: bool = False,
        keep_recent: int = 64,
        seed: int = 42,
    ):
        super().__init__()
        self.head_dim = head_dim
        self.bits = bits
        self.use_qjl = use_qjl
        self.keep_recent = keep_recent

        if use_qjl:
            self.quantizer = TurboQuantProd(head_dim, bits, seed)
        else:
            self.quantizer = TurboQuantMSE(head_dim, bits, seed)

        # State: compressed past + full-precision recent
        # QJL mode: list of dicts (TurboQuantProd output)
        # MSE mode: list of (norms, indices) tuples
        self._compressed_k: list[dict[str, Tensor] | tuple[Tensor, Tensor]] = []
        self._compressed_v: list[dict[str, Tensor] | tuple[Tensor, Tensor]] = []
        self._recent_k: Optional[Tensor] = None
        self._recent_v: Optional[Tensor] = None
        self._seq_len: int = 0

    def reset(self):
        """Clear the cache."""
        self._compressed_k.clear()
        self._compressed_v.clear()
        self._recent_k = None
        self._recent_v = None
        self._seq_len = 0

    @torch.no_grad()
    def update(self, key: Tensor, value: Tensor) -> tuple[Tensor, Tensor]:
        """Add new KV pairs and return full (decompressed) KV for attention.

        Args:
            key: New keys, shape (batch, num_kv_heads, seq_len, head_dim).
            value: New values, same shape.

        Returns:
            full_k: All keys (decompressed past + recent), for attention.
            full_v: All values (decompressed past + recent), for attention.
        """
        bsz, num_heads, new_seq, dim = key.shape

        # Append new tokens to recent buffer
        if self._recent_k is not None:
            all_recent_k = torch.cat([self._recent_k, key], dim=2)
            all_recent_v = torch.cat([self._recent_v, value], dim=2)
        else:
            all_recent_k = key
            all_recent_v = value

        recent_len = all_recent_k.shape[2]

        # If recent buffer exceeds limit, compress oldest tokens
        if recent_len > self.keep_recent:
            n_to_compress = recent_len - self.keep_recent
            to_compress_k = all_recent_k[:, :, :n_to_compress, :]
            to_compress_v = all_recent_v[:, :, :n_to_compress, :]

            # Quantize per-head and store only what's needed for dequantize
            if self.use_qjl:
                # TurboQuantProd.quantize() returns dict — store as-is
                self._compressed_k.append(self.quantizer.quantize(to_compress_k))
                self._compressed_v.append(self.quantizer.quantize(to_compress_v))
            else:
                # TurboQuantMSE.quantize() returns (reconstructed, norms, indices)
                # Discard `reconstructed` — only store (norms, indices) for dequantize
                _, norms_k, indices_k = self.quantizer.quantize(to_compress_k)
                _, norms_v, indices_v = self.quantizer.quantize(to_compress_v)
                self._compressed_k.append((norms_k, indices_k))
                self._compressed_v.append((norms_v, indices_v))

            # Keep only recent tokens in full precision
            all_recent_k = all_recent_k[:, :, n_to_compress:, :]
            all_recent_v = all_recent_v[:, :, n_to_compress:, :]

        self._recent_k = all_recent_k
        self._recent_v = all_recent_v
        self._seq_len += new_seq

        # Reconstruct full KV for attention
        parts_k = []
        parts_v = []

        for comp_k, comp_v in zip(self._compressed_k, self._compressed_v):
            if self.use_qjl:
                # TurboQuantProd: comp is a dict, dequantize(dict) -> Tensor
                parts_k.append(self.quantizer.dequantize(comp_k))
                parts_v.append(self.quantizer.dequantize(comp_v))
            else:
                # TurboQuantMSE: comp is (norms, indices) tuple
                norms_k, indices_k = comp_k
                norms_v, indices_v = comp_v
                parts_k.append(self.quantizer.dequantize(indices_k, norms_k))
                parts_v.append(self.quantizer.dequantize(indices_v, norms_v))

        parts_k.append(self._recent_k)
        parts_v.append(self._recent_v)

        full_k = torch.cat(parts_k, dim=2) if len(parts_k) > 1 else parts_k[0]
        full_v = torch.cat(parts_v, dim=2) if len(parts_v) > 1 else parts_v[0]

        return full_k, full_v

    @property
    def seq_len(self) -> int:
        return self._seq_len

    def memory_info(self) -> dict[str, float]:
        """Estimate memory usage of compressed vs uncompressed cache."""
        total_compressed_tokens = 0
        for comp in self._compressed_k:
            if isinstance(comp, dict):
                # TurboQuantProd: dict with "mse_indices" key
                total_compressed_tokens += comp["mse_indices"].shape[2]
            else:
                # TurboQuantMSE: (norms, indices) tuple
                # norms shape: (batch, heads, seq), indices shape: (batch, heads, seq, dim)
                total_compressed_tokens += comp[1].shape[2]

        recent_tokens = self._recent_k.shape[2] if self._recent_k is not None else 0

        # Bits per token per head (K or V)
        full_bits = self.head_dim * 16  # fp16
        if self.use_qjl:
            compressed_bits = self.head_dim * self.bits + 16 + 16  # indices + signs + norms
        else:
            compressed_bits = self.head_dim * self.bits + 16  # indices + norm

        full_size = (total_compressed_tokens + recent_tokens) * full_bits * 2  # K + V
        compressed_size = total_compressed_tokens * compressed_bits * 2 + recent_tokens * full_bits * 2

        return {
            "compressed_tokens": total_compressed_tokens,
            "recent_tokens": recent_tokens,
            "total_tokens": total_compressed_tokens + recent_tokens,
            "full_size_bits": full_size,
            "compressed_size_bits": compressed_size,
            "compression_ratio": full_size / max(compressed_size, 1),
        }
