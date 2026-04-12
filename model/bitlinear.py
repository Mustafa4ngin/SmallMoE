"""
BitLinear — 1.58-bit linear layer for BitNet b1.58.

Implements ternary weight quantization {-1, 0, +1} via Straight-Through
Estimator (STE) during training, and 8-bit absmax activation quantization.

Reference: "The Era of 1-bit LLMs" (arXiv:2402.17764)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Quantization primitives
# ---------------------------------------------------------------------------

class WeightQuantSTE(torch.autograd.Function):
    """Ternary weight quantization with Straight-Through Estimator.

    Forward:  w_q = round(clamp(w / scale, -1, 1))  →  values in {-1, 0, +1}
    Backward: grad flows through as if quantization did not happen (STE).
    """

    @staticmethod
    def forward(ctx, weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # scale = mean(|W|)  (absmean method from BitNet b1.58)
        scale = weight.abs().mean().clamp(min=1e-5)
        # quantize to ternary
        w_q = (weight / scale).round().clamp(-1, 1)
        # Save scale for potential use in backward or advanced quant methods
        ctx.save_for_backward(scale.unsqueeze(0))
        return w_q, scale

    @staticmethod
    def backward(ctx, grad_wq, grad_scale):
        # STE: pass gradient straight through to the single input (weight).
        # grad_scale is intentionally ignored — scale is not differentiable.
        return grad_wq  # single return for single input


def activation_quant(x: torch.Tensor, bits: int = 8) -> torch.Tensor:
    """Per-token absmax activation quantization (simulated, stays in float).

    Quantizes to [-Q_b, Q_b] where Q_b = 2^(bits-1) - 1 = 127 for 8-bit.
    This is a *simulated* quantization: values are rounded then de-scaled,
    so the tensor stays in its original dtype for gradient flow.
    """
    Q_b = (1 << (bits - 1)) - 1  # 127 for 8-bit
    scale = Q_b / x.abs().max(dim=-1, keepdim=True).values.clamp(min=1e-5)
    x_q = (x * scale).round().clamp(-Q_b, Q_b) / scale
    return x_q


# ---------------------------------------------------------------------------
# RMSNorm (sub-layer norm used in BitNet)
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x * norm).type_as(x) * self.weight


# ---------------------------------------------------------------------------
# BitLinear — the core building block
# ---------------------------------------------------------------------------

class BitLinear(nn.Module):
    """Linear layer with BitNet b1.58 quantization.

    During training:
        - Weights are quantized to ternary {-1, 0, +1} * scale via STE
        - Input activations are quantized to 8-bit via absmax
        - Gradients flow through both quantizations (STE)

    During inference (after export):
        - Weights are stored as int2 (ternary)
        - Activations are quantized to int8 on-the-fly

    If use_rms_norm=True, an RMSNorm is applied to the input before
    quantization (codys12/Qwen3-8B-BitNet style).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        input_bits: int = 8,
        use_rms_norm: bool = False,
        rms_norm_eps: float = 1e-6,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.input_bits = input_bits

        # Full-precision weight for training (ternary via STE in forward)
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.kaiming_normal_(self.weight, a=0, mode="fan_in")

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.bias = None

        # Per-linear RMSNorm (codys12 style)
        if use_rms_norm:
            self.rms_norm = RMSNorm(in_features, eps=rms_norm_eps)
        else:
            self.rms_norm = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 0. Per-linear RMSNorm (if enabled)
        if self.rms_norm is not None:
            x = self.rms_norm(x)

        # 1. Quantize weights to ternary via STE
        w_q, w_scale = WeightQuantSTE.apply(self.weight)

        # 2. Quantize activations to 8-bit (simulated)
        x_q = activation_quant(x, bits=self.input_bits)

        # 3. Linear operation with quantized weight (scaled back)
        output = F.linear(x_q, w_q * w_scale, self.bias)

        return output

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, input_bits={self.input_bits}, "
            f"rms_norm={self.rms_norm is not None}"
        )
