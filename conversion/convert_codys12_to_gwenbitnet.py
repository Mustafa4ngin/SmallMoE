"""
Convert codys12/Qwen3-8B-BitNet (packed uint8 ternary) to GwenBitNet (fp32 STE-ready).

Unpacks ternary weights: uint8 packed -> float32 {-1, 0, +1} * scale
Maps tensor names from codys12 format to GwenBitNet format.
Output: model.pt compatible with training/train_tpu.py

Usage:
    python conversion/convert_codys12_to_gwenbitnet.py \
        --input Qwen3-8B-BitNet/model.safetensors \
        --output checkpoints/8b_init/model.pt \
        --config configs/gwen_bitnet_8b_config.json
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).parent.parent))


def unpack_ternary_to_float(packed: torch.Tensor, scale: float) -> torch.Tensor:
    """Unpack uint8 packed ternary to float32.

    packed: (out_features/4, in_features) uint8
    Returns: (out_features, in_features) float32, values are {-1, 0, +1} * scale
    """
    p = packed.to(torch.int32)
    vals = []
    for shift in range(4):
        vals.append(((p >> (2 * shift)) & 0x03).to(torch.float32) - 1.0)
    # Concatenate along dim 0: 4 * (N/4, K) -> (N, K)
    result = torch.cat(vals, dim=0) * scale
    return result


# Tensor name mapping: codys12 -> GwenBitNet
WEIGHT_MAP = {
    "model.embed_tokens.weight": "model.embed_tokens.weight",
    "model.norm.weight": "model.norm.weight",
    "lm_head.weight": "lm_head.weight",
    "lm_head.weight_scale": None,  # consumed during unpack
    "lm_head.rms_norm.weight": "lm_head.rms_norm.weight",
}

LAYER_WEIGHT_MAP = {
    "input_layernorm.weight": "input_layernorm.weight",
    "post_attention_layernorm.weight": "post_attention_layernorm.weight",
    # Attention
    "self_attn.q_proj.weight": "self_attn.q_proj.weight",
    "self_attn.q_proj.weight_scale": None,
    "self_attn.q_proj.rms_norm.weight": "self_attn.q_proj.rms_norm.weight",
    "self_attn.k_proj.weight": "self_attn.k_proj.weight",
    "self_attn.k_proj.weight_scale": None,
    "self_attn.k_proj.rms_norm.weight": "self_attn.k_proj.rms_norm.weight",
    "self_attn.v_proj.weight": "self_attn.v_proj.weight",
    "self_attn.v_proj.weight_scale": None,
    "self_attn.v_proj.rms_norm.weight": "self_attn.v_proj.rms_norm.weight",
    "self_attn.o_proj.weight": "self_attn.o_proj.weight",
    "self_attn.o_proj.weight_scale": None,
    "self_attn.o_proj.rms_norm.weight": "self_attn.o_proj.rms_norm.weight",
    "self_attn.q_norm.weight": "self_attn.q_norm.weight",
    "self_attn.k_norm.weight": "self_attn.k_norm.weight",
    # MLP
    "mlp.gate_proj.weight": "mlp.gate_proj.weight",
    "mlp.gate_proj.weight_scale": None,
    "mlp.gate_proj.rms_norm.weight": "mlp.gate_proj.rms_norm.weight",
    "mlp.up_proj.weight": "mlp.up_proj.weight",
    "mlp.up_proj.weight_scale": None,
    "mlp.up_proj.rms_norm.weight": "mlp.up_proj.rms_norm.weight",
    "mlp.down_proj.weight": "mlp.down_proj.weight",
    "mlp.down_proj.weight_scale": None,
    "mlp.down_proj.rms_norm.weight": "mlp.down_proj.rms_norm.weight",
}

PACKED_SUFFIXES = (
    "q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight",
    "gate_proj.weight", "up_proj.weight", "down_proj.weight",
    "lm_head.weight",
)


def convert(args):
    print(f"Loading {args.input}...")
    sf = safe_open(str(args.input), framework="pt")
    all_keys = list(sf.keys())
    print(f"  {len(all_keys)} tensors")

    # Collect scales
    scales = {}
    for k in all_keys:
        if k.endswith(".weight_scale"):
            scales[k.replace(".weight_scale", ".weight")] = sf.get_tensor(k).item()
    print(f"  {len(scales)} weight scales")

    state_dict = {}
    converted = 0
    skipped = 0

    for key in all_keys:
        if key.endswith(".weight_scale"):
            skipped += 1
            continue

        tensor = sf.get_tensor(key)

        # Check if this is a packed weight that needs unpacking
        is_packed = (tensor.dtype == torch.uint8 and tensor.dim() == 2
                     and key.endswith(PACKED_SUFFIXES))

        if is_packed:
            scale = scales.get(key, 1.0)
            # Unpack to float32
            tensor = unpack_ternary_to_float(tensor, scale)
            print(f"  UNPACK {key}: {tensor.shape} scale={scale:.2f}")
        else:
            # Convert bf16 -> f32
            tensor = tensor.float()

        state_dict[key] = tensor
        converted += 1

    print(f"\nConverted: {converted}, Skipped: {skipped}")

    # Save
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Saving to {output_path}...")
    torch.save(state_dict, output_path)

    # Also save config
    if args.config:
        import shutil
        config_dest = output_path.parent / "config.json"
        shutil.copy(args.config, config_dest)
        print(f"Config copied to {config_dest}")

    size_gb = output_path.stat().st_size / 1e9
    print(f"Done! {output_path} ({size_gb:.1f} GB)")


def main():
    parser = argparse.ArgumentParser(description="Convert codys12 to GwenBitNet")
    parser.add_argument("--input", type=str, required=True,
                        help="Path to codys12 model.safetensors")
    parser.add_argument("--output", type=str, required=True,
                        help="Output model.pt path")
    parser.add_argument("--config", type=str, default="configs/gwen_bitnet_8b_config.json",
                        help="Config JSON to copy alongside model")
    args = parser.parse_args()
    convert(args)


if __name__ == "__main__":
    main()
