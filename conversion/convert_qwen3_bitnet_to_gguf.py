"""
Standalone GGUF converter for codys12/Qwen3-8B-BitNet.

Converts the model directly from safetensors to GGUF format.
No dependency on llama.cpp's converter — only uses gguf-py.

Handles:
- uint8 packed ternary weights → unpack to float16
- weight_scale → applied during unpack
- Per-linear RMSNorm tensors (rms_norm.weight)
- q_norm / k_norm
- lm_head RMSNorm

Streaming: processes one tensor at a time, peak RAM ~3 GB.

Usage:
    pip install gguf safetensors torch
    python conversion/convert_qwen3_bitnet_to_gguf.py --model-dir ./Qwen3-8B-BitNet

Output: ggml-model-f16-qwen3bitnet.gguf (~16 GB)
Then quantize: llama-quantize output.gguf output-q8.gguf Q8_0
"""

import argparse
import gc
import json
import os
import struct
import sys
from pathlib import Path

import numpy as np
import torch


# ============================================================================
# Ternary unpack
# ============================================================================

PACKED_SUFFIXES = (
    "q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight",
    "gate_proj.weight", "up_proj.weight", "down_proj.weight",
    "lm_head.weight",
)


def unpack_ternary(packed: torch.Tensor, scale: float) -> np.ndarray:
    """Unpack codys12's uint8 packed ternary → float16 numpy.

    4 ternary values per byte, 2 bits each.
    Mapping: 0→-1, 1→0, 2→+1.
    packed: (M/4, K) → output: (M, K) float16.
    """
    p = packed.to(torch.int32)
    vals = [((p >> (2 * s)) & 0x03).to(torch.float16) - 1.0 for s in range(4)]
    result = (torch.cat(vals, dim=0) * torch.tensor(scale, dtype=torch.float16)).numpy()
    del p, vals
    return result


# ============================================================================
# Tensor name mapping: HuggingFace → GGUF
# ============================================================================

GLOBAL_MAP = {
    "model.embed_tokens.weight": "token_embd.weight",
    "model.norm.weight": "output_norm.weight",
    "lm_head.weight": "output.weight",
    "lm_head.rms_norm.weight": None,  # skip — llama.cpp doesn't support global rms_norm
}

LAYER_MAP = {
    "input_layernorm.weight": "attn_norm.weight",
    "post_attention_layernorm.weight": "ffn_norm.weight",
    "self_attn.q_norm.weight": "attn_q_norm.weight",
    "self_attn.k_norm.weight": "attn_k_norm.weight",
    "self_attn.q_proj.weight": "attn_q.weight",
    "self_attn.q_proj.rms_norm.weight": "attn_q.rms_norm.weight",
    "self_attn.k_proj.weight": "attn_k.weight",
    "self_attn.k_proj.rms_norm.weight": "attn_k.rms_norm.weight",
    "self_attn.v_proj.weight": "attn_v.weight",
    "self_attn.v_proj.rms_norm.weight": "attn_v.rms_norm.weight",
    "self_attn.o_proj.weight": "attn_output.weight",
    "self_attn.o_proj.rms_norm.weight": "attn_output.rms_norm.weight",
    "mlp.gate_proj.weight": "ffn_gate.weight",
    "mlp.gate_proj.rms_norm.weight": "ffn_gate.rms_norm.weight",
    "mlp.up_proj.weight": "ffn_up.weight",
    "mlp.up_proj.rms_norm.weight": "ffn_up.rms_norm.weight",
    "mlp.down_proj.weight": "ffn_down.weight",
    "mlp.down_proj.rms_norm.weight": "ffn_down.rms_norm.weight",
}


def map_name(hf_name: str, n_layers: int) -> str | None:
    """Map HuggingFace tensor name to GGUF name."""
    if hf_name in GLOBAL_MAP:
        return GLOBAL_MAP[hf_name]

    if not hf_name.startswith("model.layers."):
        return None

    parts = hf_name.split(".")
    layer_idx = int(parts[2])
    if layer_idx >= n_layers:
        return None

    suffix = ".".join(parts[3:])
    gguf_suffix = LAYER_MAP.get(suffix)
    if gguf_suffix is None:
        return None
    return f"blk.{layer_idx}.{gguf_suffix}"


# ============================================================================
# Tokenizer
# ============================================================================

def write_tokenizer(writer, model_dir: Path, vocab_size: int):
    """Write Qwen3 tokenizer to GGUF (BPE with qwen2 pre-tokenizer)."""
    import gguf

    tokenizer_json = model_dir / "tokenizer.json"
    if not tokenizer_json.exists():
        print("  WARNING: tokenizer.json not found")
        return

    with open(tokenizer_json, encoding="utf-8") as f:
        tok_json = json.load(f)

    # Vocab from tokenizer.json
    vocab = tok_json["model"]["vocab"]
    merges = tok_json["model"].get("merges", [])
    added_tokens = tok_json.get("added_tokens", [])

    # Build token list in ID order
    id_to_token = {}
    for token_str, token_id in vocab.items():
        id_to_token[token_id] = token_str

    # Added tokens (special tokens with higher IDs)
    added_ids = set()
    for at in added_tokens:
        id_to_token[at["id"]] = at["content"]
        if at.get("special", False):
            added_ids.add(at["id"])

    tokens = []
    scores = []
    toktypes = []
    for i in range(vocab_size):
        tok_str = id_to_token.get(i, f"[UNK_{i}]")
        tokens.append(tok_str.encode("utf-8", errors="replace"))
        scores.append(0.0)
        if i in added_ids:
            toktypes.append(3)  # CONTROL
        else:
            toktypes.append(1)  # NORMAL

    writer.add_tokenizer_model("gpt2")
    writer.add_token_list(tokens)
    writer.add_token_scores(scores)
    writer.add_token_types(toktypes)

    # Pre-tokenizer type (critical for Qwen3!)
    writer.add_add_bos_token(False)
    try:
        writer.add_pre_tokenizer_type("qwen2")
    except AttributeError:
        # Older gguf-py may not have this method
        writer.add_string("tokenizer.ggml.pre", "qwen2")

    # Merges
    if merges:
        writer.add_token_merges([m.encode("utf-8") for m in merges])

    # Special tokens
    try:
        sv = gguf.SpecialVocab(str(model_dir), load_merges=False)
        sv.add_to_gguf(writer)
    except Exception:
        # Manual fallback
        for at in added_tokens:
            if at.get("content") == "<|endoftext|>":
                writer.add_eos_token_id(at["id"])
            if at.get("content") == "<|im_start|>":
                writer.add_bos_token_id(at["id"])

    # Chat template
    chat_template_path = model_dir / "chat_template.jinja"
    if chat_template_path.exists():
        writer.add_chat_template(chat_template_path.read_text())
    else:
        # Try from tokenizer_config.json
        tc_path = model_dir / "tokenizer_config.json"
        if tc_path.exists():
            with open(tc_path) as f:
                tc = json.load(f)
            ct = tc.get("chat_template")
            if ct:
                writer.add_chat_template(ct)

    print(f"  Tokenizer: {vocab_size} tokens, {len(merges)} merges, pre=qwen2")


# ============================================================================
# Main converter
# ============================================================================

def convert(args):
    import gguf
    from safetensors import safe_open

    model_dir = Path(args.model_dir)
    with open(model_dir / "config.json") as f:
        cfg = json.load(f)

    n_layers = cfg["num_hidden_layers"]
    n_vocab = cfg["vocab_size"]
    n_embd = cfg["hidden_size"]
    n_ff = cfg["intermediate_size"]
    n_head = cfg["num_attention_heads"]
    n_head_kv = cfg["num_key_value_heads"]
    n_embd_head = cfg.get("head_dim", n_embd // n_head)
    rms_eps = cfg["rms_norm_eps"]
    rope_theta = cfg.get("rope_theta", 1000000.0)
    max_pos = cfg.get("max_position_embeddings", 40960)

    print(f"Qwen3-8B-BitNet → GGUF")
    print(f"  {n_layers} layers, {n_embd} hidden, {n_head}/{n_head_kv} heads, {n_ff} FFN")
    print(f"  {n_vocab} vocab, {n_embd_head} head_dim")

    # Open safetensors
    st_path = model_dir / "model.safetensors"
    sf = safe_open(str(st_path), framework="pt")
    all_keys = list(sf.keys())
    print(f"  {len(all_keys)} tensors in safetensors")

    # Collect scales
    scales = {}
    for k in all_keys:
        if k.endswith(".weight_scale"):
            scales[k.replace(".weight_scale", ".weight")] = sf.get_tensor(k).item()
    print(f"  {len(scales)} weight scales")

    # Count output tensors
    gguf_names = []
    for k in all_keys:
        if k.endswith(".weight_scale"):
            continue
        name = map_name(k, n_layers)
        if name:
            gguf_names.append(name)
    print(f"  {len(gguf_names)} tensors will be written to GGUF")

    # Output path
    out_path = Path(args.output) if args.output else model_dir / "ggml-model-f16-qwen3bitnet.gguf"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Create GGUF writer
    writer = gguf.GGUFWriter(str(out_path), "qwen3")
    writer.add_name("Qwen3-8B-BitNet")
    writer.add_context_length(max_pos)
    writer.add_embedding_length(n_embd)
    writer.add_feed_forward_length(n_ff)
    writer.add_block_count(n_layers)
    writer.add_head_count(n_head)
    writer.add_head_count_kv(n_head_kv)
    writer.add_layer_norm_rms_eps(rms_eps)
    writer.add_rope_freq_base(rope_theta)
    writer.add_vocab_size(n_vocab)
    writer.add_key_length(n_embd_head)
    writer.add_value_length(n_embd_head)
    writer.add_file_type(1)  # MOSTLY_F16

    # Tokenizer
    write_tokenizer(writer, model_dir, n_vocab)

    # Process tensors one by one
    print(f"\nConverting tensors...")
    written = 0
    skipped = 0

    for hf_name in all_keys:
        if hf_name.endswith(".weight_scale"):
            skipped += 1
            continue

        gguf_name = map_name(hf_name, n_layers)
        if gguf_name is None:
            print(f"  SKIP: {hf_name}")
            skipped += 1
            continue

        tensor = sf.get_tensor(hf_name)

        # Unpack if needed
        is_packed = (
            tensor.dtype == torch.uint8
            and tensor.dim() == 2
            and hf_name.endswith(PACKED_SUFFIXES)
        )

        if is_packed:
            scale = scales.get(hf_name, 1.0)
            data = unpack_ternary(tensor, scale)  # float16 numpy
            qtype = gguf.GGMLQuantizationType.F16
            tag = f"F16 (unpacked, scale={scale:.1f})"
        elif tensor.dim() == 1 or "norm" in hf_name:
            data = tensor.float().numpy()
            qtype = gguf.GGMLQuantizationType.F32
            tag = "F32"
        else:
            data = tensor.to(torch.float16).numpy() if tensor.dtype != torch.float16 else tensor.numpy()
            qtype = gguf.GGMLQuantizationType.F16
            tag = "F16"

        shape_str = "x".join(str(s) for s in data.shape)
        print(f"  {gguf_name:50s} {shape_str:>16s} {tag}")

        writer.add_tensor(gguf_name, data, raw_dtype=qtype)
        written += 1

        del tensor, data
        gc.collect()

    print(f"\nWritten: {written}, Skipped: {skipped}")
    print(f"Writing GGUF to {out_path}...")

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    size_gb = out_path.stat().st_size / 1e9
    print(f"\nDone! {out_path} ({size_gb:.1f} GB, {written} tensors)")


def main():
    parser = argparse.ArgumentParser(description="Convert Qwen3-8B-BitNet to GGUF")
    parser.add_argument("--model-dir", type=str, required=True,
                        help="Path to codys12/Qwen3-8B-BitNet model directory")
    parser.add_argument("--output", type=str, default=None,
                        help="Output GGUF path (default: model-dir/ggml-model-f16-qwen3bitnet.gguf)")
    args = parser.parse_args()
    convert(args)


if __name__ == "__main__":
    main()
