#!/usr/bin/env python3
"""
Convert Hugging Face tokenizer.json to the custom tokenizer.bin format
used by the GwenBitNet C inference engine.

Usage:
    python conversion/convert_tokenizer_to_bin.py \
        --input  Qwen3.5-2B/tokenizer.json \
        --output tokenizer.bin \
        --bos 248043 --eos 248044 --pad 248043
"""

import argparse
import json
import struct
from typing import Dict, List, Tuple

MAGIC = b"GWTK"
VERSION = 1


def load_hf_tokenizer(json_path: str) -> Tuple[Dict[str, int], List[Tuple[str, str]], Dict[str, int]]:
    """Load vocab, merges and special tokens from tokenizer.json (supports Qwen3.5 nested structure)"""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Qwen3.5 stores vocab/merges inside "model"
    model = data.get("model", data)
    vocab: Dict[str, int] = model.get("vocab", data.get("vocab", {}))
    merges_raw: List[str] = model.get("merges", data.get("merges", []))
    added_tokens: List[dict] = data.get("added_tokens", [])

    # Build merges as list of (a, b) pairs
    merges: List[Tuple[str, str]] = []
    for m in merges_raw:
        if isinstance(m, str):
            parts = m.split()
            if len(parts) == 2:
                merges.append((parts[0], parts[1]))

    # Special tokens
    specials: Dict[str, int] = {}
    for tok in added_tokens:
        if "content" in tok and "id" in tok:
            specials[tok["content"]] = tok["id"]

    return vocab, merges, specials


def build_id_to_token(vocab: Dict[str, int]) -> List[str]:
    """Return list of tokens sorted by id"""
    max_id = max(vocab.values())
    id_to_token = [""] * (max_id + 1)
    for token, idx in vocab.items():
        if 0 <= idx <= max_id:
            id_to_token[idx] = token
    return id_to_token


def build_merges(vocab: Dict[str, int], merges: List[Tuple[str, str]]) -> List[Tuple[int, int, int]]:
    """Convert string merges to (a_id, b_id, merged_id).
    If the merged token string is not in vocab, we assign a new id (max_id + 1 + index).
    This ensures we write exactly as many merges as declared in the header.
    """
    result = []
    max_id = max(vocab.values()) if vocab else 0
    extra_id = max_id + 1

    for a, b in merges:
        if a in vocab and b in vocab:
            a_id = vocab[a]
            b_id = vocab[b]
            merged = a + b
            if merged in vocab:
                merged_id = vocab[merged]
            else:
                # Assign a new id for the merged token
                merged_id = extra_id
                extra_id += 1
            result.append((a_id, b_id, merged_id))
    return result


def get_special_ids(specials: Dict[str, int], args) -> Tuple[int, int, int]:
    """Resolve bos / eos / pad ids with fallbacks for multiple model families"""
    if args.bos is not None:
        bos = args.bos
    else:
        # Try Qwen first, then Mixtral/Llama, then generic
        bos = specials.get("<|im_start|>",
              specials.get("<s>",
              specials.get("[BOS]", -1)))

    if args.eos is not None:
        eos = args.eos
    else:
        eos = specials.get("<|im_end|>",
              specials.get("</s>",
              specials.get("[EOS]", -1)))

    pad = args.pad if args.pad is not None else bos
    return bos, eos, pad


def write_tokenizer_bin(
    output_path: str,
    id_to_token: List[str],
    merges: List[Tuple[int, int, int]],
    specials: Dict[str, int],
    bos_id: int,
    eos_id: int,
    pad_id: int,
    num_merges: int = None,
    num_specials: int = None,
):
    """Write the custom .bin format expected by the C engine"""
    if num_merges is None:
        num_merges = len(merges)
    if num_specials is None:
        num_specials = len(specials)

    with open(output_path, "wb") as f:
        # Header
        f.write(MAGIC)
        f.write(struct.pack("<I", VERSION))
        f.write(struct.pack("<I", len(id_to_token)))
        f.write(struct.pack("<I", num_merges))
        f.write(struct.pack("<I", num_specials))
        f.write(struct.pack("<i", bos_id))
        f.write(struct.pack("<i", eos_id))
        f.write(struct.pack("<i", pad_id))

        # Vocab
        for token in id_to_token:
            token_bytes = token.encode("utf-8")
            f.write(struct.pack("<H", len(token_bytes)))
            if token_bytes:
                f.write(token_bytes)

        # Merges
        for a_id, b_id, merged_id in merges:
            f.write(struct.pack("<I", a_id))
            f.write(struct.pack("<I", b_id))
            f.write(struct.pack("<I", merged_id))

        # Special tokens (we just write the ids, loader skips the section)
        for tok_id in list(specials.values())[:num_specials]:
            f.write(struct.pack("<I", tok_id))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to tokenizer.json")
    parser.add_argument("--output", required=True, help="Output tokenizer.bin path")
    parser.add_argument("--bos", type=int, default=None)
    parser.add_argument("--eos", type=int, default=None)
    parser.add_argument("--pad", type=int, default=None)
    args = parser.parse_args()

    print(f"Loading {args.input} ...")
    vocab, merges_str, specials = load_hf_tokenizer(args.input)

    print(f"  Vocab size: {len(vocab)}")
    print(f"  Merges:     {len(merges_str)}")
    print(f"  Specials:   {len(specials)}")

    id_to_token = build_id_to_token(vocab)
    merges = build_merges(vocab, merges_str)

    # Important: we must use the actual number of merges we will write
    num_merges_to_write = len(merges)
    print(f"  Valid merges to write: {num_merges_to_write} (out of {len(merges_str)})")

    bos_id, eos_id, pad_id = get_special_ids(specials, args)
    print(f"  BOS={bos_id}, EOS={eos_id}, PAD={pad_id}")

    # Workaround: set num_specials=0 to avoid potential loader issues
    # (the important IDs are already in the header)
    num_specials_to_write = 0

    print(f"Writing {args.output} ...")
    write_tokenizer_bin(args.output, id_to_token, merges, specials,
                        bos_id, eos_id, pad_id, num_merges_to_write, num_specials_to_write)
    print("Done.")


if __name__ == "__main__":
    main()
