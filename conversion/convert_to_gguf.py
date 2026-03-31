"""
Convert trained GwenBitNet model to GGUF format for BitNet.cpp inference.

This script converts the PyTorch model weights (ternary) into the GGUF
format that BitNet.cpp understands, using the BitNet architecture type.

Supports three output modes:
  - f16:  Ternary weights stored as float16 (portable, works with llama.cpp)
  - tl1:  BitNet.cpp native TL1 packing (requires kernel_config.ini)
  - tl2:  BitNet.cpp native TL2 packing (requires kernel_config.ini)

Usage:
    # Float16 (safe default — always works)
    python conversion/convert_to_gguf.py \\
        --model-dir checkpoints/final \\
        --outtype f16

    # TL1 (BitNet.cpp optimized — requires setup_env.py first)
    python conversion/convert_to_gguf.py \\
        --model-dir checkpoints/final \\
        --outtype tl1 \\
        --bitnet-dir ~/BitNet

Prerequisites:
    pip install ~/BitNet/3rdparty/llama.cpp/gguf-py
"""

import argparse
import configparser
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Resolve BitNet paths
# ---------------------------------------------------------------------------

def find_bitnet_root(cli_arg: str | None = None) -> Path:
    """Find BitNet installation directory."""
    candidates = [
        cli_arg,
        os.environ.get("BITNET_ROOT"),
        str(Path.home() / "BitNet"),
    ]
    for c in candidates:
        if c and Path(c).is_dir() and (Path(c) / "3rdparty" / "llama.cpp" / "gguf-py").is_dir():
            return Path(c)
    raise FileNotFoundError(
        "BitNet root not found. Pass --bitnet-dir or set BITNET_ROOT env var.\n"
        "Expected: <bitnet_root>/3rdparty/llama.cpp/gguf-py/"
    )


# ---------------------------------------------------------------------------
# Tensor name mapping: PyTorch state_dict → GGUF (BitNet architecture)
# ---------------------------------------------------------------------------

# Non-layer tensors
TENSOR_MAP_GLOBAL = {
    "model.embed_tokens.weight": "token_embd.weight",
    "model.norm.weight": "output_norm.weight",
    "lm_head.weight": "output.weight",
}

# Per-layer tensors — {i} is replaced with layer index
TENSOR_MAP_LAYER = {
    "model.layers.{i}.input_layernorm.weight": "blk.{i}.attn_norm.weight",
    "model.layers.{i}.post_attention_layernorm.weight": "blk.{i}.ffn_norm.weight",
    "model.layers.{i}.self_attn.q_proj.weight": "blk.{i}.attn_q.weight",
    "model.layers.{i}.self_attn.k_proj.weight": "blk.{i}.attn_k.weight",
    "model.layers.{i}.self_attn.v_proj.weight": "blk.{i}.attn_v.weight",
    "model.layers.{i}.self_attn.o_proj.weight": "blk.{i}.attn_output.weight",
    "model.layers.{i}.self_attn.attn_sub_norm.weight": "blk.{i}.attn_sub_norm.weight",
    "model.layers.{i}.mlp.gate_proj.weight": "blk.{i}.ffn_gate.weight",
    "model.layers.{i}.mlp.up_proj.weight": "blk.{i}.ffn_up.weight",
    "model.layers.{i}.mlp.down_proj.weight": "blk.{i}.ffn_down.weight",
    "model.layers.{i}.mlp.ffn_sub_norm.weight": "blk.{i}.ffn_sub_norm.weight",
}

# Tensor names that should be quantized (BitLinear weights)
QUANTIZABLE_SUFFIXES = (
    "q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight",
    "gate_proj.weight", "up_proj.weight", "down_proj.weight",
)


def map_tensor_name(pytorch_name: str, num_layers: int) -> str | None:
    """Map PyTorch tensor name to GGUF tensor name."""
    if pytorch_name in TENSOR_MAP_GLOBAL:
        return TENSOR_MAP_GLOBAL[pytorch_name]

    # Extract layer index from name (e.g. "model.layers.5.self_attn.q_proj.weight")
    parts = pytorch_name.split(".")
    layer_idx = None
    for part in parts:
        if part.isdecimal():
            layer_idx = int(part)
            break

    if layer_idx is not None and layer_idx < num_layers:
        for pt_pattern, gguf_pattern in TENSOR_MAP_LAYER.items():
            if pytorch_name == pt_pattern.format(i=layer_idx):
                return gguf_pattern.format(i=layer_idx)

    return None


def is_quantizable_weight(pytorch_name: str) -> bool:
    """Check if this tensor is a BitLinear weight that should be ternary-quantized."""
    return pytorch_name.endswith(QUANTIZABLE_SUFFIXES)


# ---------------------------------------------------------------------------
# Weight quantization (ternary)
# ---------------------------------------------------------------------------

def weight_quant_ternary(data: np.ndarray) -> np.ndarray:
    """Quantize weight to ternary {-1, 0, +1} * scale (absmean method).

    Returns float-valued array where values are exactly {-scale, 0, +scale}.
    """
    scale = np.abs(data).mean()
    if scale < 1e-5:
        return data
    w_q = np.round(np.clip(data / scale, -1, 1)) * scale
    return w_q


# ---------------------------------------------------------------------------
# TL1 / TL2 packing (ported from BitNet.cpp's convert-hf-to-gguf-bitnet.py)
# ---------------------------------------------------------------------------

def load_kernel_config(bitnet_root: Path) -> configparser.ConfigParser:
    """Load kernel_config.ini from BitNet installation."""
    config_path = bitnet_root / "include" / "kernel_config.ini"
    if not config_path.exists():
        raise FileNotFoundError(
            f"kernel_config.ini not found at {config_path}\n"
            "Run BitNet's setup_env.py first to generate kernel configurations,\n"
            "or use --outtype f16 for a portable output."
        )
    config = configparser.ConfigParser()
    config.read(str(config_path))
    return config


def find_kernel_params(config: configparser.ConfigParser, M: int, K: int) -> tuple[int, int, int, int]:
    """Find TL1/TL2 kernel parameters for given matrix dimensions."""
    for section in config.sections():
        if int(config.get(section, "m")) == M and int(config.get(section, "k")) == K:
            BM = int(config.get(section, "bm"))
            BY = int(config.get(section, "bk"))
            bm = int(config.get(section, "bmm"))
            by = 256 // bm
            return BM, BY, bm, by
    raise ValueError(
        f"No kernel config found for weight shape ({M}, {K}).\n"
        "This means BitNet.cpp has not been configured for this model size.\n"
        "Run: python setup_env.py -m <model_dir> -q tl1\n"
        "Or use --outtype f16 for a portable output."
    )


def process_tl1(weight: np.ndarray, BM: int, BY: int, bm: int, by: int, M: int, K: int) -> np.ndarray:
    """TL1 bit-packing layout transformation (from BitNet.cpp)."""
    weight = weight.reshape((M, K // 2)).astype(np.uint8)
    weight = weight.reshape((M // BM, BM, K // 2)).transpose(0, 2, 1)
    weight = weight.reshape((M // BM, K // BY, BY // 2, BM)).transpose(0, 1, 3, 2)
    weight = weight.reshape((M // BM, K // BY, BM // bm, bm, BY // 2)).transpose(0, 1, 2, 4, 3)
    weight = weight.reshape((M // BM, K // BY, BM // bm, BY // by, by // 2, bm)).transpose(0, 1, 2, 3, 5, 4)
    weight = weight.reshape((M // BM, K // BY, BM // bm, BY // by, bm // 16, 16, by // 2)).transpose(0, 1, 2, 3, 4, 6, 5)
    weight = weight.reshape((M // BM, K // BY, BM // bm, BY // by, bm // 16, by // 4, 4 // 2, 16)).transpose(0, 1, 2, 3, 4, 5, 7, 6)
    weight = weight.reshape((M * K // 16 // 4, 16, 4 // 2))
    weight_0 = weight[:, :, 0] << 4
    weight_1 = weight[:, :, 1]
    weight = weight_0 + weight_1
    return weight


def preprocess_weights_tl1(w: np.ndarray, kernel_config: configparser.ConfigParser) -> np.ndarray:
    """Convert ternary weight matrix to TL1 packed format."""
    M, K = w.shape

    # Ensure ternary: sign(w) gives {-1, 0, +1}
    weight = np.where(np.abs(w) < 1e-6, 0, w).astype(np.float32)
    weight = np.sign(weight)
    weight_num = np.prod(weight.shape)

    BM, BY, bm, by = find_kernel_params(kernel_config, M, K)

    # Pack pairs of ternary values into bytes
    weight = np.reshape(weight, (weight_num // 2, 2))
    hi_weight = np.multiply(np.split(weight, 2, axis=1)[0], 3)
    lo_weight = np.split(weight, 2, axis=1)[1]
    weight = np.reshape((hi_weight + lo_weight), weight_num // 2)
    weight = weight + 4
    weight = np.reshape(weight, (M, K // 2)).astype(np.uint8)

    weight = process_tl1(weight, BM, BY, bm, by, M, K)
    return weight


def transform_to_tl1(data: np.ndarray, kernel_config: configparser.ConfigParser) -> tuple[np.ndarray, np.ndarray]:
    """Transform weight to TL1 format, returning (packed_data, scale)."""
    scale = np.array([np.max(np.abs(data))], dtype=np.float32)
    packed = preprocess_weights_tl1(data, kernel_config)
    return packed, scale


# ---------------------------------------------------------------------------
# Tokenizer writing
# ---------------------------------------------------------------------------

def write_tokenizer(writer, model_dir: Path, vocab_size: int) -> bool:
    """Write tokenizer data to GGUF using HuggingFace tokenizer files.

    Returns True if tokenizer was written successfully.
    """
    tokenizer_json = model_dir / "tokenizer.json"
    tokenizer_config = model_dir / "tokenizer_config.json"

    if not tokenizer_json.exists():
        print("  WARNING: tokenizer.json not found — GGUF will have no vocab.")
        print("  Make sure to save tokenizer with: tokenizer.save_pretrained(model_dir)")
        return False

    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    except Exception as e:
        print(f"  WARNING: Could not load tokenizer: {e}")
        return False

    print("  Loading tokenizer...")

    # Build token list
    tokens: list[bytes] = []
    scores: list[float] = []
    toktypes: list[int] = []

    for i in range(vocab_size):
        token = tokenizer.convert_ids_to_tokens(i)
        if token is None:
            token = f"[UNK_{i}]"
        tokens.append(token.encode("utf-8", errors="replace"))
        scores.append(0.0)
        # Mark special tokens
        if i in tokenizer.all_special_ids:
            toktypes.append(3)  # CONTROL
        else:
            toktypes.append(1)  # NORMAL

    writer.add_tokenizer_model("gpt2")
    writer.add_token_list(tokens)
    writer.add_token_scores(scores)
    writer.add_token_types(toktypes)

    # Write special tokens via gguf.SpecialVocab if available
    try:
        special_vocab = gguf.SpecialVocab(str(model_dir), load_merges=True)
        special_vocab.add_to_gguf(writer)
        print("  Special vocab and merges written.")
    except Exception as e:
        print(f"  Note: SpecialVocab fallback — {e}")
        # Manual fallback for critical special tokens
        if hasattr(tokenizer, "bos_token_id") and tokenizer.bos_token_id is not None:
            writer.add_bos_token_id(tokenizer.bos_token_id)
        if hasattr(tokenizer, "eos_token_id") and tokenizer.eos_token_id is not None:
            writer.add_eos_token_id(tokenizer.eos_token_id)
        if hasattr(tokenizer, "pad_token_id") and tokenizer.pad_token_id is not None:
            writer.add_pad_token_id(tokenizer.pad_token_id)

    print(f"  Tokenizer: {vocab_size} tokens written.")
    return True


# ---------------------------------------------------------------------------
# Main conversion
# ---------------------------------------------------------------------------

def convert(args):
    # Resolve BitNet root (needed for gguf-py import and kernel configs)
    bitnet_root = find_bitnet_root(args.bitnet_dir)
    sys.path.insert(0, str(bitnet_root / "3rdparty" / "llama.cpp" / "gguf-py"))
    global gguf
    import gguf

    model_dir = Path(args.model_dir)

    # ---- Load config ----
    config_path = model_dir / "config.json"
    if not config_path.exists():
        print(f"Error: config.json not found in {model_dir}")
        sys.exit(1)

    with open(config_path) as f:
        config_dict = json.load(f)

    # Add project root for config class
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from model.configuration_gwen_bitnet import GwenBitNetConfig

    config = GwenBitNetConfig(**{k: v for k, v in config_dict.items() if not k.startswith("_")})

    print(f"Model: GwenBitNet")
    print(f"  Hidden:   {config.hidden_size}")
    print(f"  Layers:   {config.num_hidden_layers}")
    print(f"  Heads:    {config.num_attention_heads} (KV: {config.num_key_value_heads})")
    print(f"  Head dim: {config.head_dim}")
    print(f"  FFN:      {config.intermediate_size}")
    print(f"  Vocab:    {config.vocab_size}")
    print(f"  Output:   {args.outtype}")
    print()

    # ---- Load kernel config if needed ----
    kernel_config = None
    if args.outtype in ("tl1", "tl2"):
        try:
            kernel_config = load_kernel_config(bitnet_root)
            print(f"  Loaded kernel_config.ini from {bitnet_root / 'include'}")
        except FileNotFoundError as e:
            print(f"\nError: {e}")
            sys.exit(1)

    # ---- Load model weights ----
    model_path = model_dir / "model.pt"
    checkpoint_path = model_dir / "checkpoint.pt"

    if model_path.exists():
        print(f"Loading weights from {model_path}...")
        state_dict = torch.load(model_path, map_location="cpu", weights_only=True)
    elif checkpoint_path.exists():
        print(f"Loading weights from {checkpoint_path}...")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        state_dict = checkpoint["model_state_dict"]
    else:
        print(f"Error: No model weights found in {model_dir}")
        print(f"  Expected: model.pt or checkpoint.pt")
        sys.exit(1)

    # ---- Output path ----
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = model_dir / f"ggml-model-{args.outtype}.gguf"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # ---- Determine file type for GGUF header ----
    ftype_map = {
        "f32": gguf.GGMLQuantizationType.F32,
        "f16": gguf.GGMLQuantizationType.F16,
        "tl1": gguf.GGMLQuantizationType.TL1,
        "tl2": gguf.GGMLQuantizationType.TL2,
    }
    file_type = ftype_map[args.outtype]

    # ---- Create GGUF writer ----
    writer = gguf.GGUFWriter(str(output_path), "bitnet")

    # ---- Write model hyperparameters ----
    writer.add_name("GwenBitNet")
    writer.add_context_length(config.max_position_embeddings)
    writer.add_embedding_length(config.hidden_size)
    writer.add_feed_forward_length(config.intermediate_size)
    writer.add_block_count(config.num_hidden_layers)
    writer.add_head_count(config.num_attention_heads)
    writer.add_head_count_kv(config.num_key_value_heads)
    writer.add_layer_norm_rms_eps(config.rms_norm_eps)
    writer.add_rope_freq_base(config.rope_theta)
    writer.add_vocab_size(config.vocab_size)
    writer.add_file_type(file_type)

    # RoPE scaling
    writer.add_rope_scaling_type(gguf.RopeScalingType.LINEAR)
    writer.add_rope_scaling_factor(1.0)

    # ---- Write tokenizer ----
    write_tokenizer(writer, model_dir, config.vocab_size)

    # ---- Convert and write tensors ----
    print(f"\nConverting {len(state_dict)} tensors...")
    converted = 0
    skipped = 0

    for name, tensor in state_dict.items():
        gguf_name = map_tensor_name(name, config.num_hidden_layers)

        if gguf_name is None:
            print(f"  SKIP: {name}")
            skipped += 1
            continue

        # Convert to float32 numpy
        data = tensor.float().numpy()
        original_shape = data.shape
        n_dims = len(data.shape)

        # Determine tensor category
        is_embedding = "embd" in gguf_name or "output.weight" in gguf_name
        is_norm = gguf_name.endswith("_norm.weight")
        should_quantize = is_quantizable_weight(name)

        # Apply ternary quantization for BitLinear weights
        if should_quantize:
            data = weight_quant_ternary(data)

        # Determine storage format
        if is_norm or n_dims == 1:
            # Norms and 1D tensors: always f32
            data = data.astype(np.float32)
            data_qtype = gguf.GGMLQuantizationType.F32

        elif is_embedding:
            # Embeddings: f32 (not quantized to ternary)
            data = data.astype(np.float32)
            data_qtype = gguf.GGMLQuantizationType.F32

        elif should_quantize and args.outtype == "tl1" and kernel_config is not None:
            # TL1 packing for BitLinear weights
            try:
                packed_data, scale = transform_to_tl1(data, kernel_config)
                data_qtype = gguf.GGMLQuantizationType.TL1
                # Write the packed weight
                shape_str = "x".join(str(s) for s in reversed(original_shape))
                print(f"  {gguf_name:50s} {shape_str:>20s} {data_qtype.name}")
                writer.add_tensor(gguf_name, packed_data, raw_shape=original_shape, raw_dtype=data_qtype)
                # Write the scale tensor
                writer.add_tensor(gguf_name + "_scale", scale, raw_dtype=gguf.GGMLQuantizationType.F32)
                converted += 1
                continue
            except (ValueError, NotImplementedError) as e:
                print(f"  WARNING: TL1 packing failed for {gguf_name}: {e}")
                print(f"           Falling back to f16 for this tensor.")
                data = data.astype(np.float16)
                data_qtype = gguf.GGMLQuantizationType.F16

        else:
            # Default: f16 for 2D weight tensors
            data = data.astype(np.float16)
            data_qtype = gguf.GGMLQuantizationType.F16

        shape_str = "x".join(str(s) for s in reversed(original_shape))
        print(f"  {gguf_name:50s} {shape_str:>20s} {data_qtype.name}")
        writer.add_tensor(gguf_name, data, raw_dtype=data_qtype)
        converted += 1

    # ---- Write to file ----
    print(f"\nConverted: {converted}, Skipped: {skipped}")
    print(f"Writing GGUF to {output_path}...")

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    file_size = output_path.stat().st_size / 1e6
    print(f"\nDone! Output: {output_path} ({file_size:.1f} MB)")
    print(f"\nTo run inference with BitNet.cpp:")
    print(f"  python {bitnet_root}/run_inference.py -m {output_path} -p 'Hello' -cnv")

    if args.outtype == "f16":
        print(f"\nNote: f16 output is portable but not optimized for BitNet.cpp.")
        print(f"For optimized inference, re-convert with --outtype tl1 after running:")
        print(f"  cd {bitnet_root} && python setup_env.py -m {model_dir} -q tl1")


def main():
    parser = argparse.ArgumentParser(
        description="Convert GwenBitNet to GGUF for BitNet.cpp inference",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Safe default (always works):
  python conversion/convert_to_gguf.py --model-dir checkpoints/final --outtype f16

  # BitNet.cpp optimized (requires setup_env.py first):
  python conversion/convert_to_gguf.py --model-dir checkpoints/final --outtype tl1
        """,
    )
    parser.add_argument("--model-dir", type=str, required=True,
                        help="Directory with model.pt (or checkpoint.pt) and config.json")
    parser.add_argument("--output", type=str, default=None,
                        help="Output GGUF file path (default: <model-dir>/ggml-model-<outtype>.gguf)")
    parser.add_argument("--outtype", type=str, default="f16",
                        choices=["f16", "f32", "tl1", "tl2"],
                        help="Output format: f16 (portable), f32, tl1 (BitNet.cpp optimized), tl2")
    parser.add_argument("--bitnet-dir", type=str, default=None,
                        help="Path to BitNet installation (default: ~/BitNet or $BITNET_ROOT)")
    args = parser.parse_args()
    convert(args)


if __name__ == "__main__":
    main()
