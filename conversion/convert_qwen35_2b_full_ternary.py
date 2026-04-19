"""
Convert partially-converted Qwen3.5-2B safetensors to fully packed ternary.

The input file (model.safetensors ~2.1GB) already has:
  - Full attention Q/K/V/O + FFN: packed uint8 ternary ✓
  - lm_head: packed uint8 ternary ✓
  - GDN projections (in_proj_qkv/a/b/z, out_proj): still bf16 ✗
  - Norms, embedding: bf16 (kept as-is)
  - A_log, dt_bias: bf16 scalars (kept as-is)
  - conv1d.weight: bf16 3D tensor (kept as-is)

This script quantizes the remaining bf16 GDN projections to packed ternary,
producing a ~800MB-1GB fully packed model.

Usage:
    python conversion/convert_qwen35_2b_full_ternary.py \
        --input  ../Qwen3.5-2B/model.safetensors \
        --output ../Qwen3.5-2B/model_ternary.safetensors
"""

import argparse
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


# GDN projection suffixes that need ternary packing
GDN_PROJ_SUFFIXES = (
    "in_proj_qkv.weight",
    "in_proj_a.weight",
    "in_proj_b.weight",
    "in_proj_z.weight",
    "out_proj.weight",
)

# GDN parameters that must stay fp32 (NOT ternary)
GDN_FP32_KEYWORDS = ("A_log", "dt_bias", "conv1d.weight")

# Already-packed tensors (uint8) — pass through
ALREADY_PACKED_SUFFIXES = (
    "q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight",
    "gate_proj.weight", "up_proj.weight", "down_proj.weight",
    "lm_head.weight",
)


def quantize_ternary(weight: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Quantize float weight to ternary {-1, 0, +1} and compute scale."""
    w = weight.float()
    scale = w.abs().mean().item()
    if scale < 1e-8:
        scale = 1e-8
    ternary = (w / scale).round().clamp(-1, 1).to(torch.int8)
    return ternary, scale


def pack_ternary(ternary: torch.Tensor) -> torch.Tensor:
    """Pack ternary int8 (out_features, in_features) to uint8 (out_features/4, in_features).

    codys12 layout: output rows split into 4 equal chunks,
    each chunk at a different 2-bit shift within the packed byte.
    """
    out_f, in_f = ternary.shape
    if out_f % 4 != 0:
        # Pad to multiple of 4
        pad_rows = 4 - (out_f % 4)
        ternary = torch.cat([ternary, torch.zeros(pad_rows, in_f, dtype=torch.int8)], dim=0)
        out_f = ternary.shape[0]

    quarter = out_f // 4
    mapped = (ternary + 1).to(torch.uint8)

    packed = (mapped[0*quarter:1*quarter, :] |
              (mapped[1*quarter:2*quarter, :] << 2) |
              (mapped[2*quarter:3*quarter, :] << 4) |
              (mapped[3*quarter:4*quarter, :] << 6))

    return packed


def is_gdn_projection(name: str) -> bool:
    """Check if tensor is a GDN projection that needs ternary packing."""
    return "linear_attn." in name and name.endswith(GDN_PROJ_SUFFIXES)


def is_gdn_fp32_param(name: str) -> bool:
    """Check if tensor is a GDN fp32 parameter (A_log, dt_bias, conv1d)."""
    return any(kw in name for kw in GDN_FP32_KEYWORDS)


def is_already_packed(name: str, dtype) -> bool:
    """Check if tensor is already packed uint8."""
    return dtype == torch.uint8


def convert(args):
    input_path = Path(args.input)
    output_path = Path(args.output)

    print(f"Loading {input_path}...")
    sf = safe_open(str(input_path), framework="pt")
    all_keys = list(sf.keys())
    print(f"  {len(all_keys)} tensors")

    output_tensors = {}
    stats = {"pass_through": 0, "packed_new": 0, "norm_bf16": 0, "fp32_param": 0}

    for name in all_keys:
        tensor = sf.get_tensor(name)

        # 1. Already packed uint8 (attention + FFN + lm_head) — pass through
        if is_already_packed(name, tensor.dtype):
            output_tensors[name] = tensor
            stats["pass_through"] += 1
            continue

        # 2. Weight scale tensors — pass through
        if name.endswith(".weight_scale"):
            output_tensors[name] = tensor
            stats["pass_through"] += 1
            continue

        # 3. GDN fp32 parameters (A_log, dt_bias, conv1d) — keep as f32
        if is_gdn_fp32_param(name):
            output_tensors[name] = tensor.float()
            stats["fp32_param"] += 1
            continue

        # 4. GDN projections (bf16) — quantize + pack to ternary
        if is_gdn_projection(name):
            w = tensor.float()
            # Handle 2D weights only
            if w.dim() != 2:
                print(f"  [WARN] {name}: dim={w.dim()}, keeping bf16")
                output_tensors[name] = tensor.to(torch.bfloat16)
                stats["norm_bf16"] += 1
                continue

            if w.shape[0] % 4 != 0:
                print(f"  [WARN] {name}: out_features={w.shape[0]} not div by 4, padding")

            ternary, scale = quantize_ternary(w)
            packed = pack_ternary(ternary)
            output_tensors[name] = packed
            output_tensors[name.replace(".weight", ".weight_scale")] = torch.tensor([scale], dtype=torch.float32)
            stats["packed_new"] += 1
            print(f"  PACK {name}: {tensor.shape} bf16 -> {packed.shape} uint8, scale={scale:.6f}")
            continue

        # 5. Norms, embedding, other bf16 — keep as bf16
        output_tensors[name] = tensor.to(torch.bfloat16)
        stats["norm_bf16"] += 1

    print(f"\nStats: pass_through={stats['pass_through']}, "
          f"packed_new={stats['packed_new']}, "
          f"norm_bf16={stats['norm_bf16']}, "
          f"fp32_param={stats['fp32_param']}")
    print(f"Total output tensors: {len(output_tensors)}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Saving to {output_path}...")
    save_file(output_tensors, str(output_path))

    size_mb = output_path.stat().st_size / 1e6
    print(f"Done! {output_path} ({size_mb:.1f} MB)")


def main():
    parser = argparse.ArgumentParser(
        description="Convert Qwen3.5-2B to fully packed ternary safetensors"
    )
    parser.add_argument("--input", type=str, required=True,
                        help="Path to partially-converted model.safetensors")
    parser.add_argument("--output", type=str, required=True,
                        help="Output fully-packed safetensors path")
    args = parser.parse_args()
    convert(args)


if __name__ == "__main__":
    main()
