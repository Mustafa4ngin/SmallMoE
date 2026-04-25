"""
Convert Mixtral-8x7B-v0.1 (bf16 safetensors) to packed ternary format.

Quantizes all linear weights to 1.58-bit ternary {-1, 0, +1} packed uint8.
Keeps norms, embedding, and MoE router gate as bf16/f32.

Supports two packing modes:
  --packing 2bit   : 4 values/byte (codys12 layout, legacy)
  --packing base5  : 5 values/byte (1.6 bit/value, 20% smaller)

See TECHNICAL_BASE5.md for details on the base-5 packing format.

Usage:
    python conversion/convert_mixtral_to_ternary.py \\
        --input-dir  ~/Masaüstü/FastLLM/Mixtral-8x7B \\
        --output     ~/Masaüstü/FastLLM/Mixtral-8x7B/model_ternary.safetensors \\
        --packing    base5
"""

import argparse
import gc
import json
import os
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open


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


def pack_base5(ternary: torch.Tensor) -> torch.Tensor:
    """Pack ternary int8 (out_features, in_features) to uint8 1D array.

    5 ternary values per byte using base-3 positional encoding:
      byte = v0 + v1*3 + v2*9 + v3*27 + v4*81

    Each row is packed independently (padded to multiple of 5).
    Returns 1D uint8 tensor of length out_features * ceil(in_features / 5).
    C engine reads row n at offset n * packed_K where packed_K = ceil(K/5).
    """
    out_f, in_f = ternary.shape
    mapped = (ternary.numpy().astype(np.int8) + 1).astype(np.uint8)  # {-1,0,+1} -> {0,1,2}
    packed_K = (in_f + 4) // 5  # ceil(in_f / 5) = bytes per row
    pad = packed_K * 5 - in_f   # 0..4 padding values per row

    if pad > 0:
        mapped = np.concatenate([mapped, np.zeros((out_f, pad), dtype=np.uint8)], axis=1)

    groups = mapped.reshape(out_f, packed_K, 5)
    packed = (groups[:, :, 0].astype(np.uint8) +
              groups[:, :, 1].astype(np.uint8) * 3 +
              groups[:, :, 2].astype(np.uint8) * 9 +
              groups[:, :, 3].astype(np.uint8) * 27 +
              groups[:, :, 4].astype(np.uint8) * 81)

    return torch.from_numpy(packed.reshape(-1))


# Suffixes of 2D linear weights to quantize
LINEAR_SUFFIXES = (
    "q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight",
    "w1.weight", "w2.weight", "w3.weight",
)

# Tensors to keep as-is (norms, embedding, router gate)
KEEP_SUFFIXES = (
    "layernorm.weight", "norm.weight",
    "embed_tokens.weight",
    "block_sparse_moe.gate.weight",
    "lm_head.weight",
)


def should_quantize(name: str) -> bool:
    return any(name.endswith(s) for s in LINEAR_SUFFIXES)


def should_keep(name: str) -> bool:
    return any(name.endswith(s) for s in KEEP_SUFFIXES)


DTYPE_NAMES = {
    torch.uint8: "U8",
    torch.bfloat16: "BF16",
    torch.float32: "F32",
    torch.float16: "F16",
}


def tensor_bytes(t: torch.Tensor) -> bytes:
    """Get raw bytes of a tensor (works with bf16 unlike numpy)."""
    return t.contiguous().view(torch.uint8).numpy().tobytes()


def convert(args):
    input_dir = Path(args.input_dir)
    output_path = Path(args.output)
    packing = args.packing
    use_base5 = (packing == "base5")

    # Find all safetensors shards (exclude converted/ternary outputs)
    shards = sorted(input_dir.glob("model-*.safetensors"))
    if not shards:
        single = input_dir / "model.safetensors"
        if single.exists():
            shards = [single]
        else:
            print(f"Error: No safetensors files found in {input_dir}")
            sys.exit(1)

    # Exclude the output file itself if it's in the same directory
    shards = [s for s in shards if s.resolve() != output_path.resolve()]

    print(f"Found {len(shards)} shard(s)")
    print(f"Packing: {packing} ({'5 values/byte' if use_base5 else '4 values/byte'})")
    print(f"Mode: STREAMING (low memory)")

    # Streaming write: dump each tensor to a temp file, then assemble safetensors
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_data = tempfile.NamedTemporaryFile(
        dir=str(output_path.parent), suffix=".tmp", delete=False
    )
    tmp_path = tmp_data.name

    tensor_entries = {}       # name -> {dtype, shape, data_offsets}
    sf_metadata = {"packing": packing}
    data_offset = 0
    stats = {"quantized": 0, "kept_bf16": 0, "kept_f32": 0, "skipped": 0}

    try:
        for shard_path in shards:
            print(f"\nProcessing {shard_path.name}...")
            sf = safe_open(str(shard_path), framework="pt")

            for name in sf.keys():
                tensor = sf.get_tensor(name)

                if name.endswith(".weight_scale"):
                    stats["skipped"] += 1
                    del tensor
                    continue

                if should_quantize(name) and tensor.dim() == 2:
                    w = tensor.float()
                    del tensor
                    ternary, scale = quantize_ternary(w)
                    del w

                    if use_base5:
                        packed = pack_base5(ternary)
                        shape_str = f"{ternary.shape[0]},{ternary.shape[1]}"
                        sf_metadata[name + ".shape"] = shape_str
                    else:
                        packed = pack_ternary(ternary)
                    del ternary

                    # Write packed weight to temp file
                    raw = tensor_bytes(packed)
                    tmp_data.write(raw)
                    tensor_entries[name] = {
                        "dtype": DTYPE_NAMES[packed.dtype],
                        "shape": list(packed.shape),
                        "data_offsets": [data_offset, data_offset + len(raw)],
                    }
                    data_offset += len(raw)
                    del packed, raw

                    # Write scale
                    scale_t = torch.tensor([scale], dtype=torch.float32)
                    scale_name = name.replace(".weight", ".weight_scale")
                    raw_s = tensor_bytes(scale_t)
                    tmp_data.write(raw_s)
                    tensor_entries[scale_name] = {
                        "dtype": "F32",
                        "shape": list(scale_t.shape),
                        "data_offsets": [data_offset, data_offset + len(raw_s)],
                    }
                    data_offset += len(raw_s)
                    del scale_t, raw_s
                    stats["quantized"] += 1

                    orig_mb = tensor_entries[name]["data_offsets"][1] / 1e6
                    print(f"  PACK {name}: {sf_metadata.get(name + '.shape', '?')} -> "
                          f"{tensor_entries[name]['shape']} ({orig_mb:.1f} MB, scale={scale:.6f})")
                    continue

                if should_keep(name):
                    if tensor.dtype == torch.bfloat16 or tensor.dtype == torch.float16:
                        out_t = tensor.to(torch.bfloat16)
                        stats["kept_bf16"] += 1
                    else:
                        out_t = tensor.float()
                        stats["kept_f32"] += 1
                else:
                    out_t = tensor.to(torch.bfloat16)
                    stats["kept_bf16"] += 1

                del tensor
                raw = tensor_bytes(out_t)
                tmp_data.write(raw)
                tensor_entries[name] = {
                    "dtype": DTYPE_NAMES[out_t.dtype],
                    "shape": list(out_t.shape),
                    "data_offsets": [data_offset, data_offset + len(raw)],
                }
                data_offset += len(raw)
                del out_t, raw

            del sf
            gc.collect()

        tmp_data.close()

        print(f"\n{'='*60}")
        print(f"Stats:")
        print(f"  Packing:              {packing}")
        print(f"  Quantized to ternary: {stats['quantized']}")
        print(f"  Kept as bf16:         {stats['kept_bf16']}")
        print(f"  Kept as f32:          {stats['kept_f32']}")
        print(f"  Skipped:              {stats['skipped']}")
        print(f"  Total output tensors: {len(tensor_entries)}")
        print(f"  Total data bytes:     {data_offset:,}")
        print(f"{'='*60}")

        # Build safetensors header
        header_dict = {"__metadata__": sf_metadata}
        header_dict.update(tensor_entries)
        header_json = json.dumps(header_dict, ensure_ascii=False)
        header_bytes = header_json.encode("utf-8")
        # Pad to 8-byte alignment
        pad_len = (8 - (len(header_bytes) % 8)) % 8
        header_bytes += b" " * pad_len

        # Assemble final safetensors file
        print(f"\nWriting {output_path} (header {len(header_bytes):,} bytes + data {data_offset:,} bytes)...")
        with open(str(output_path), "wb") as out_f:
            out_f.write(struct.pack("<Q", len(header_bytes)))
            out_f.write(header_bytes)
            # Stream temp data in 64 MB chunks
            with open(tmp_path, "rb") as td:
                while True:
                    chunk = td.read(64 * 1024 * 1024)
                    if not chunk:
                        break
                    out_f.write(chunk)

        size_gb = output_path.stat().st_size / 1e9
        print(f"Done! {output_path} ({size_gb:.2f} GB)")

    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def main():
    parser = argparse.ArgumentParser(
        description="Convert Mixtral-8x7B to packed ternary safetensors"
    )
    parser.add_argument("--input-dir", type=str, required=True,
                        help="Directory containing Mixtral safetensors shards")
    parser.add_argument("--output", type=str, required=True,
                        help="Output packed ternary safetensors path")
    parser.add_argument("--packing", type=str, default="base5",
                        choices=["2bit", "base5"],
                        help="Packing format: base5 (5/byte, default) or 2bit (4/byte, legacy)")
    args = parser.parse_args()
    convert(args)


if __name__ == "__main__":
    main()