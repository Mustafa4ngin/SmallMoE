"""
Convert any Qwen3.5 bf16 safetensors to fully packed ternary.

Supports multi-shard input. Works for any Qwen3.5 model size (2B, 9B, 27B, etc.)
Handles multimodal models by extracting only the language model weights.

Memory-efficient: processes tensors one at a time via mmap slicing.
Large tensors (embed_tokens, lm_head) are handled specially to avoid OOM.

Tensor name remapping:
    model.language_model.X -> model.X  (strip language_model prefix)
    model.visual.*         -> SKIP     (vision encoder)
    mtp.*                  -> SKIP     (multi-token prediction)

Usage:
    python conversion/convert_qwen35_to_ternary.py \
        --input-dir  ../Qwen3.5-9B/ \
        --output     ../Qwen3.5-9B/model_ternary.safetensors
"""

import argparse
import json
import gc
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


GDN_FP32_KEYWORDS = ("A_log", "dt_bias", "conv1d.weight")

NORM_KEYWORDS = ("layernorm.weight", "_norm.weight", "norm.weight")

LINEAR_SUFFIXES = (
    "q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight",
    "gate_proj.weight", "up_proj.weight", "down_proj.weight",
    "in_proj_qkv.weight", "in_proj_a.weight", "in_proj_b.weight",
    "in_proj_z.weight", "out_proj.weight",
)

LARGE_TENSOR_THRESHOLD = 500_000_000  # 500M elements


def quantize_ternary(weight: torch.Tensor) -> tuple[torch.Tensor, float]:
    w = weight.float()
    scale = w.abs().mean().item()
    if scale < 1e-8:
        scale = 1e-8
    ternary = (w / scale).round().clamp(-1, 1).to(torch.int8)
    return ternary, scale


def pack_ternary(ternary: torch.Tensor) -> torch.Tensor:
    out_f, in_f = ternary.shape
    if out_f % 4 != 0:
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


def quantize_and_pack_chunked(sf, orig_name: str, chunk_rows: int = 16384) -> tuple[torch.Tensor, float]:
    """Quantize and pack a large tensor in row-chunks to limit peak memory.
    Returns (packed_tensor, global_scale)."""
    sl = sf.get_slice(orig_name)
    shape = sl.get_shape()
    out_f, in_f = shape[0], shape[1]

    # First pass: compute global scale (mean absolute value)
    total_abs_sum = 0.0
    total_elems = 0
    for start in range(0, out_f, chunk_rows):
        end = min(start + chunk_rows, out_f)
        chunk = sl[start:end].float()
        total_abs_sum += chunk.abs().sum().item()
        total_elems += chunk.numel()
        del chunk

    scale = total_abs_sum / total_elems
    if scale < 1e-8:
        scale = 1e-8

    # Second pass: quantize to ternary int8 row-by-row
    # Pad out_f to multiple of 4
    padded_out = out_f
    if padded_out % 4 != 0:
        padded_out += 4 - (padded_out % 4)

    ternary_full = torch.zeros(padded_out, in_f, dtype=torch.int8)
    for start in range(0, out_f, chunk_rows):
        end = min(start + chunk_rows, out_f)
        chunk = sl[start:end].float()
        ternary_full[start:end] = (chunk / scale).round().clamp(-1, 1).to(torch.int8)
        del chunk

    gc.collect()

    # Pack
    packed = pack_ternary(ternary_full)
    del ternary_full
    gc.collect()

    return packed, scale


def remap_name(name: str) -> str | None:
    if name.startswith("model.visual."):
        return None
    if name.startswith("mtp."):
        return None
    if name.startswith("model.language_model."):
        return "model." + name[len("model.language_model."):]
    return name


def should_quantize(name: str) -> bool:
    if any(name.endswith(s) for s in LINEAR_SUFFIXES):
        return True
    if name == "lm_head.weight":
        return True
    return False


def is_gdn_fp32(name: str) -> bool:
    return any(kw in name for kw in GDN_FP32_KEYWORDS)


def is_norm(name: str) -> bool:
    return any(kw in name for kw in NORM_KEYWORDS)


def is_embedding(name: str) -> bool:
    return "embed_tokens" in name


def convert(args):
    input_dir = Path(args.input_dir)
    output_path = Path(args.output)

    index_path = input_dir / "model.safetensors.index.json"
    single_path = input_dir / "model.safetensors"

    if index_path.exists():
        with open(index_path) as f:
            index = json.load(f)
        weight_map = index["weight_map"]
        shard_files = sorted(set(weight_map.values()))
        print(f"Multi-shard model: {len(shard_files)} shards, {len(weight_map)} tensors")
        total_bytes = index.get("metadata", {}).get("total_size", 0)
        if total_bytes:
            print(f"Total bf16 size: {total_bytes / 1e9:.1f} GB")
    elif single_path.exists():
        shard_files = ["model.safetensors"]
        weight_map = None
        print("Single-shard model")
    else:
        print(f"Error: no model files found in {input_dir}")
        return

    output_tensors = {}
    stats = {"quantized": 0, "kept_bf16": 0, "kept_f32": 0, "skipped": 0, "pass_through": 0}

    for shard_name in shard_files:
        shard_path = input_dir / shard_name
        print(f"\nProcessing {shard_name}...")
        sf = safe_open(str(shard_path), framework="pt")

        for name in sorted(sf.keys()):
            new_name = remap_name(name)
            if new_name is None:
                stats["skipped"] += 1
                continue

            # Get metadata without loading tensor
            sl = sf.get_slice(name)
            shape = sl.get_shape()
            dtype_str = sl.get_dtype()
            n_elems = 1
            for s in shape:
                n_elems *= s
            is_large = n_elems > LARGE_TENSOR_THRESHOLD

            # Already packed uint8 or weight_scale
            if dtype_str == "U8" or name.endswith(".weight_scale"):
                output_tensors[new_name] = sf.get_tensor(name)
                stats["pass_through"] += 1
                continue

            # Embedding: keep as bf16 (engine supports lazy bf16)
            if is_embedding(new_name):
                print(f"  KEEP {new_name}: {shape} as bf16 (embedding)")
                output_tensors[new_name] = sf.get_tensor(name).to(torch.bfloat16)
                stats["kept_bf16"] += 1
                gc.collect()
                continue

            # GDN fp32 parameters
            if is_gdn_fp32(new_name):
                output_tensors[new_name] = sf.get_tensor(name).float()
                stats["kept_f32"] += 1
                continue

            # Norm weights
            if is_norm(new_name):
                t = sf.get_tensor(name)
                if t.dtype == torch.float32:
                    output_tensors[new_name] = t
                    stats["kept_f32"] += 1
                else:
                    output_tensors[new_name] = t.to(torch.bfloat16)
                    stats["kept_bf16"] += 1
                del t
                continue

            # Linear projections -> quantize to ternary
            if should_quantize(new_name) and len(shape) == 2:
                if is_large:
                    # Chunked quantization for large tensors (lm_head etc.)
                    print(f"  PACK {new_name}: {shape} (chunked)...", end="", flush=True)
                    packed, scale = quantize_and_pack_chunked(sf, name)
                    print(f" -> {list(packed.shape)} uint8, scale={scale:.6f}")
                else:
                    # Normal quantization
                    tensor = sf.get_tensor(name).float()
                    ternary, scale = quantize_ternary(tensor)
                    del tensor
                    packed = pack_ternary(ternary)
                    del ternary
                    print(f"  PACK {new_name}: {shape} -> {list(packed.shape)} uint8, scale={scale:.6f}")

                output_tensors[new_name] = packed
                scale_name = new_name.replace(".weight", ".weight_scale")
                output_tensors[scale_name] = torch.tensor([scale], dtype=torch.float32)
                stats["quantized"] += 1
                del packed
                gc.collect()
                continue

            # Everything else -> keep as bf16
            output_tensors[new_name] = sf.get_tensor(name).to(torch.bfloat16)
            stats["kept_bf16"] += 1

        del sf
        gc.collect()

    print(f"\n{'='*60}")
    print(f"Stats:")
    print(f"  Quantized to ternary: {stats['quantized']}")
    print(f"  Kept as bf16:         {stats['kept_bf16']}")
    print(f"  Kept as f32:          {stats['kept_f32']}")
    print(f"  Pass-through (uint8): {stats['pass_through']}")
    print(f"  Skipped (vision/mtp): {stats['skipped']}")
    print(f"  Total output tensors: {len(output_tensors)}")

    # Estimate output size
    total_out = sum(t.numel() * t.element_size() for t in output_tensors.values())
    print(f"  Est. output size:     {total_out / 1e9:.2f} GB")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"\nSaving to {output_path}...")
    save_file(output_tensors, str(output_path))

    size_mb = output_path.stat().st_size / 1e6
    print(f"Done! {output_path} ({size_mb:.1f} MB)")


def main():
    parser = argparse.ArgumentParser(
        description="Convert Qwen3.5 bf16 safetensors to fully packed ternary"
    )
    parser.add_argument("--input-dir", type=str, required=True,
                        help="Directory containing model shards + config.json")
    parser.add_argument("--output", type=str, required=True,
                        help="Output fully-packed safetensors path")
    args = parser.parse_args()
    convert(args)


if __name__ == "__main__":
    main()
