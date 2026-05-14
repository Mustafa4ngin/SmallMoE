"""LoRA adapter for BitLinear layers in GwenBitNet.

Fine-tunes a frozen ternary model by adding low-rank A/B matrices
alongside each BitLinear projection. During training only A, B, and
normalization parameters are updated. After training, A*B is merged
back into the full-precision weight, then re-quantized to ternary.

Usage:
    model = GwenBitNetForCausalLM(config)
    load_pretrained_weights(model, ...)
    lora_params = apply_lora(model, rank=64, alpha=128)
    optimizer = AdamW(lora_params, lr=5e-4)
    # train ...
    merge_lora(model)
    # re-quantize and export
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .bitlinear import BitLinear, RMSNorm, activation_quant


class LoRABitLinear(nn.Module):
    """BitLinear with LoRA side-path.

    Wraps an existing BitLinear and adds trainable low-rank matrices.
    The original BitLinear weight is frozen; only A, B are trained.

    Forward:
        base_out = original_bitlinear(x)  # ternary quantized path
        lora_out = (x @ A) @ B * (alpha / rank)
        return base_out + lora_out
    """

    def __init__(self, base: BitLinear, rank: int = 64, alpha: float = 128.0,
                 dropout: float = 0.0):
        super().__init__()
        self.base = base
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        in_f = base.in_features
        out_f = base.out_features

        # A: (in_features, rank) - Kaiming init
        self.lora_A = nn.Parameter(torch.empty(in_f, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        # B: (rank, out_features) - zero init (so LoRA starts as identity)
        self.lora_B = nn.Parameter(torch.zeros(rank, out_f))

        self.lora_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Base path: frozen BitLinear (ternary quantized)
        base_out = self.base(x)

        # LoRA path: full-precision low-rank update
        # Must apply same RMSNorm as base so merge (W += A@B) is consistent.
        # base.forward does: rms_norm(x) -> quant -> matmul
        # LoRA does:         rms_norm(x) -> matmul(A) -> matmul(B)
        # After merge: base.forward does rms_norm(x) -> quant -> matmul(W + A@B)
        lora_input = x
        if self.base.rms_norm is not None:
            lora_input = self.base.rms_norm(lora_input)
        lora_input = self.lora_dropout(lora_input)
        lora_input = activation_quant(lora_input, bits=self.base.input_bits)
        lora_out = (lora_input @ self.lora_A) @ self.lora_B * self.scaling

        return base_out + lora_out

    def merge(self) -> BitLinear:
        """Merge LoRA weights into base BitLinear and return it.

        After merge, base.weight contains the updated full-precision weight.
        Re-quantization to ternary happens automatically in BitLinear.forward
        via WeightQuantSTE.
        """
        with torch.no_grad():
            # delta_W = A @ B * scaling, shape (in_features, out_features)
            # BitLinear.weight is (out_features, in_features)
            delta = (self.lora_A @ self.lora_B * self.scaling).T
            self.base.weight.add_(delta.to(self.base.weight.dtype))
        return self.base

    def extra_repr(self) -> str:
        return (
            f"rank={self.rank}, alpha={self.alpha}, "
            f"scaling={self.scaling:.3f}, "
            f"base=({self.base.in_features}, {self.base.out_features})"
        )


# ---------------------------------------------------------------------------
# Apply / Remove LoRA
# ---------------------------------------------------------------------------

# Which BitLinear projections to wrap with LoRA
DEFAULT_TARGET_MODULES = {
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
}


def apply_lora(
    model: nn.Module,
    rank: int = 64,
    alpha: float = 128.0,
    dropout: float = 0.0,
    target_modules: set[str] | None = None,
    train_norms: bool = True,
    train_embed: bool = False,
    train_lm_head: bool = False,
) -> list[nn.Parameter]:
    """Apply LoRA adapters to a GwenBitNet model.

    1. Freezes ALL parameters
    2. Wraps target BitLinear modules with LoRABitLinear
    3. Unfreezes LoRA A/B + optionally norms/embed/lm_head

    Args:
        model: GwenBitNetForCausalLM instance with pretrained weights loaded.
        rank: LoRA rank (typical: 32-128).
        alpha: LoRA scaling factor (typical: 2*rank).
        dropout: Dropout on LoRA input (0 = disabled).
        target_modules: Set of module name suffixes to wrap.
        train_norms: Also train RMSNorm/LayerNorm parameters.
        train_embed: Also train embedding weights.
        train_lm_head: Also train lm_head weights.

    Returns:
        List of trainable parameters (for optimizer).
    """
    if target_modules is None:
        target_modules = DEFAULT_TARGET_MODULES

    # Step 1: Freeze everything
    for p in model.parameters():
        p.requires_grad = False

    # Step 2: Replace target BitLinear modules with LoRABitLinear
    _replaced = 0
    for name, module in list(model.named_modules()):
        if not isinstance(module, BitLinear):
            continue

        # Check if this module's name ends with a target suffix
        short_name = name.split(".")[-1]
        if short_name not in target_modules:
            continue

        # Don't wrap lm_head unless explicitly requested
        if "lm_head" in name and not train_lm_head:
            continue

        # Create LoRA wrapper
        lora_module = LoRABitLinear(module, rank=rank, alpha=alpha, dropout=dropout)

        # Replace in parent
        parts = name.split(".")
        parent = model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], lora_module)
        _replaced += 1

    # Step 3: Unfreeze LoRA parameters
    trainable = []
    for name, p in model.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            p.requires_grad = True
            trainable.append(p)
        elif train_norms and ("norm" in name or "layernorm" in name):
            p.requires_grad = True
            trainable.append(p)
        elif train_embed and "embed_tokens" in name:
            p.requires_grad = True
            trainable.append(p)
        elif train_lm_head and "lm_head" in name and "lora" not in name:
            p.requires_grad = True
            trainable.append(p)

    total = sum(p.numel() for p in model.parameters())
    lora_total = sum(p.numel() for p in trainable)
    print(f"[LoRA] Applied to {_replaced} BitLinear modules")
    print(f"[LoRA] Rank={rank}, Alpha={alpha}")
    print(f"[LoRA] Trainable: {lora_total:,} / {total:,} ({100*lora_total/total:.2f}%)")

    return trainable


def merge_lora(model: nn.Module) -> int:
    """Merge all LoRA adapters back into base BitLinear weights.

    After merging, the model can be exported/quantized normally.
    LoRABitLinear modules are replaced with their base BitLinear.

    Returns:
        Number of modules merged.
    """
    merged = 0
    for name, module in list(model.named_modules()):
        if not isinstance(module, LoRABitLinear):
            continue

        base = module.merge()

        parts = name.split(".")
        parent = model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], base)
        merged += 1

    print(f"[LoRA] Merged {merged} adapters into base weights")
    return merged


def save_lora_only(model: nn.Module, path: str):
    """Save only LoRA adapter weights (small file).

    Saves lora_A, lora_B, and any unfrozen norm/embed weights.
    """
    state = {}
    for name, p in model.named_parameters():
        if p.requires_grad:
            state[name] = p.data.cpu()

    torch.save(state, path)
    size_mb = sum(v.numel() * v.element_size() for v in state.values()) / 1e6
    print(f"[LoRA] Saved {len(state)} tensors ({size_mb:.1f} MB) to {path}")


def load_lora_only(model: nn.Module, path: str):
    """Load LoRA adapter weights (after apply_lora has been called)."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    missing, unexpected = [], []
    model_state = dict(model.named_parameters())

    for name, tensor in state.items():
        if name in model_state:
            model_state[name].data.copy_(tensor)
        else:
            unexpected.append(name)

    for name, p in model.named_parameters():
        if p.requires_grad and name not in state:
            missing.append(name)

    if missing:
        print(f"[LoRA] Warning: {len(missing)} missing keys")
    if unexpected:
        print(f"[LoRA] Warning: {len(unexpected)} unexpected keys")
    print(f"[LoRA] Loaded {len(state)} tensors from {path}")
