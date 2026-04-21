"""Re-quantize GwenBitNet merged weights to packed ternary safetensors.

After LoRA training + merge, weights are float32. This script:
1. Loads the merged model.pt
2. Quantizes linear weights to ternary {-1, 0, +1}
3. Packs 4 ternary values per uint8 byte
4. Saves as safetensors (compatible with C inference engine)

Usage:
    python conversion/requantize_to_safetensors.py \
        --input checkpoints/8b_lora/final/model.pt \
        --config configs/gwen_bitnet_8b_config.json \
        --output checkpoints/8b_lora/final/model.safetensors
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file


# Weight names that should be packed as ternary
# Standard attention/FFN projections
TERNARY_SUFFIXES = (
    "q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight",
    "gate_proj.weight", "up_proj.weight", "down_proj.weight",
    "lm_head.weight",
    # GDN (linear_attn) projections — Qwen3.5: 16/32/64 out_features are 4-divisible
    "in_proj_qkv.weight", "in_proj_a.weight", "in_proj_b.weight", "in_proj_z.weight",
    "out_proj.weight",
)

# Gated DeltaNet (linear_attn) special tensors — fp32 parameters (NOT ternary)
# A_log, dt_bias: fp32 decay parameters for recurrent state update
# conv1d.weight: fp32 convolution kernel (k=4)
# norm.weight: bf16 (caught by NORM_KEYWORDS, not in GDN_SPECIAL)
# in_proj_*/out_proj: NOT in GDN_SPECIAL — they are ternary-packed via TERNARY_SUFFIXES
GDN_SPECIAL = (
    "A_log", "dt_bias", "conv1d.weight",
)

# Weight names that are per-linear RMSNorm (keep as bf16)
NORM_KEYWORDS = ("norm", "layernorm")


def quantize_ternary(weight: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Quantize float weight to ternary {-1, 0, +1} and compute scale.

    Returns:
        ternary: int8 tensor with values in {-1, 0, +1}
        scale: float, mean(|W|)
    """
    scale = weight.abs().mean().item()
    if scale < 1e-8:
        scale = 1e-8
    ternary = (weight / scale).round().clamp(-1, 1).to(torch.int8)
    return ternary, scale


def pack_ternary(ternary: torch.Tensor) -> torch.Tensor:
    """Pack ternary int8 (out_features, in_features) to uint8 (out_features/4, in_features).

    Matches codys12 format: output rows are split into 4 equal chunks,
    each chunk stored at a different 2-bit shift within the packed byte.

    shift 0 (bits 0-1): rows [0, N/4)
    shift 1 (bits 2-3): rows [N/4, N/2)
    shift 2 (bits 4-5): rows [N/2, 3N/4)
    shift 3 (bits 6-7): rows [3N/4, N)

    Unpack: for shift in range(4): vals.append(((packed >> 2*shift) & 3) - 1)
            result = torch.cat(vals, dim=0)  # (N, K)
    """
    out_f, in_f = ternary.shape
    assert out_f % 4 == 0, f"out_features must be divisible by 4, got {out_f}"

    quarter = out_f // 4
    # Map {-1, 0, +1} -> {0, 1, 2}
    mapped = (ternary + 1).to(torch.uint8)

    # Split into 4 chunks of (N/4, K) and pack into shifts
    packed = (mapped[0*quarter:1*quarter, :] |
              (mapped[1*quarter:2*quarter, :] << 2) |
              (mapped[2*quarter:3*quarter, :] << 4) |
              (mapped[3*quarter:4*quarter, :] << 6))

    return packed


def convert(args):
    print(f"Loading {args.input}...")
    input_path = Path(args.input)
    if input_path.suffix == ".safetensors":
        from safetensors.torch import load_file
        state_dict = load_file(str(input_path))
    else:
        state_dict = torch.load(args.input, map_location="cpu", weights_only=True)
    print(f"  {len(state_dict)} tensors")

    # Read sizes from config (pruning DISABLED by default for quality)
    # Pruning destroys model quality (e.g., 6144→1536 = 75% FFN capacity loss)
    # Only enable if explicitly needed for memory-constrained quantized models
    intermediate_size = None
    vocab_size = None
    prune_ffn = False  # DEFAULT: NO PRUNING (harika proje için)
    prune_vocab = False
    if args.config:
        with open(args.config) as f:
            cfg = json.load(f)
        intermediate_size = cfg.get("intermediate_size")
        vocab_size = cfg.get("vocab_size")
        # Pruning only if config has "_prune_*": true (opt-in, not default)
        prune_ffn = cfg.get("_prune_ffn", False)
        prune_vocab = cfg.get("_prune_vocab", False)
        if prune_ffn and intermediate_size:
            print(f"[INFO] FFN pruning enabled (intermediate_size={intermediate_size})")
        elif intermediate_size:
            print(f"[INFO] Using intermediate_size={intermediate_size} from config (FFN pruning DISABLED for quality)")
        if prune_vocab and vocab_size:
            print(f"[INFO] Vocab pruning enabled (vocab_size={vocab_size})")
        elif vocab_size:
            print(f"[INFO] Using vocab_size={vocab_size} from config (vocab pruning DISABLED for quality)")

    output_tensors = {}
    stats = {"packed": 0, "norm": 0, "other": 0}

    for name, tensor in state_dict.items():
        # Skip LoRA artifacts if any remain
        if "lora_A" in name or "lora_B" in name or "lora_dropout" in name:
            continue
        # NOTE: linear_attn (Gated DeltaNet) tensors are NO LONGER skipped.
        # Engine supports GDN (gated_delta_net_forward + model_load loading).
        # Keeping linear_attn tensors allows hybrid Qwen3.5 models to use
        # linear attention path for ~75% of layers (3/4 pattern).

        # Check GDN special tensors FIRST (before ternary check)
        # These must NOT be packed as ternary (fp32 params or bf16 projections)
        if any(s in name for s in GDN_SPECIAL):
            output_tensors[name] = tensor
            if "norm" in name:
                stats["norm"] += 1
            else:
                stats["other"] += 1
            continue  # Skip to next tensor

        # Determine if this is a ternary weight
        is_ternary = name.endswith(TERNARY_SUFFIXES)
        is_norm = any(kw in name for kw in NORM_KEYWORDS)

        if is_ternary:
            # Prune FFN only if prune_ffn=True (opt-in, disabled by default for quality)
            if prune_ffn and intermediate_size and "mlp" in name:
                if "down_proj" in name:
                    if tensor.shape[1] > intermediate_size:
                        print(f"[INFO] Pruning {name}: {tensor.shape} -> [{tensor.shape[0]}, {intermediate_size}]")
                        tensor = tensor[:, :intermediate_size]
                else:
                    if tensor.shape[0] > intermediate_size:
                        print(f"[INFO] Pruning {name}: {tensor.shape} -> [{intermediate_size}, {tensor.shape[1]}]")
                        tensor = tensor[:intermediate_size, :]
            
            # Prune lm_head vocab only if prune_vocab=True (opt-in)
            if prune_vocab and vocab_size and name == "lm_head.weight":
                if tensor.shape[0] > vocab_size:
                    print(f"[INFO] Pruning {name}: {tensor.shape} -> [{vocab_size}, {tensor.shape[1]}]")
                    tensor = tensor[:vocab_size, :]
            
            # Quantize + pack (requires out_features % 4 == 0)
            if tensor.shape[0] % 4 != 0:
                print(f"[WARN] Cannot pack {name}: out_features={tensor.shape[0]} not divisible by 4, keeping bf16")
                output_tensors[name] = tensor.to(torch.bfloat16)
                stats["other"] += 1
            else:
                ternary, scale = quantize_ternary(tensor.float())
                packed = pack_ternary(ternary)
                output_tensors[name] = packed
                output_tensors[name.replace(".weight", ".weight_scale")] = torch.tensor([scale], dtype=torch.float32)
                stats["packed"] += 1
                print(f"  PACK {name}: {tensor.shape} -> {packed.shape}, scale={scale:.4f}")
        
        elif is_norm or tensor.dim() == 1:
            # Standard norms (RMSNorm weights) — bf16
            output_tensors[name] = tensor.to(torch.bfloat16)
            stats["norm"] += 1
        
        else:
            # Embeddings, misc — bf16
            output_tensors[name] = tensor.to(torch.bfloat16)
            stats["other"] += 1

    print(f"\nPacked: {stats['packed']}, Norms: {stats['norm']}, Other: {stats['other']}")

    # Save
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Saving to {output_path}...")
    save_file(output_tensors, str(output_path))

    size_mb = output_path.stat().st_size / 1e6
    print(f"Done! {output_path} ({size_mb:.1f} MB)")

    # Copy config
    if args.config:
        import shutil
        config_dest = output_path.parent / "config.json"
        if not config_dest.exists():
            shutil.copy(args.config, config_dest)
            print(f"Config copied to {config_dest}")


def main():
    parser = argparse.ArgumentParser(description="Re-quantize merged weights to packed ternary safetensors")
    parser.add_argument("--input", type=str, required=True,
                        help="Path to merged model.pt (float32)")
    parser.add_argument("--config", type=str, default="configs/gwen_bitnet_8b_config.json",
                        help="Model config JSON")
    parser.add_argument("--output", type=str, required=True,
                        help="Output safetensors path")
    args = parser.parse_args()
    convert(args)


def self_test():
    """Quick 10-second test: pack a small random weight and verify shapes."""
    print("Running self-test...")
    torch.manual_seed(42)
    # Simulate gate_proj: out=1536, in=2048 (div by 4)
    w = torch.randn(1536, 2048)
    ternary, scale = quantize_ternary(w)
    packed = pack_ternary(ternary)
    print(f"  gate_proj test: {w.shape} -> packed {packed.shape} (expected [384, 2048])")
    print(f"    scale={scale:.6f}")
    assert packed.shape == (384, 2048), f"gate_proj packing failed: {packed.shape}"

    # Simulate down_proj: out=2048, in=1536
    w2 = torch.randn(2048, 1536)
    ternary2, scale2 = quantize_ternary(w2)
    packed2 = pack_ternary(ternary2)
    print(f"  down_proj test: {w2.shape} -> packed {packed2.shape} (expected [512, 1536])")
    print(f"    scale={scale2:.6f}")
    assert packed2.shape == (512, 1536), f"down_proj packing failed: {packed2.shape}"

    print("Self-test PASSED. No crashes, shapes correct.")
    return True


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        self_test()
    else:
        main()
