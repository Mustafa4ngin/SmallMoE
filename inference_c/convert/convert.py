"""
Convert tokenizer.json -> tokenizer.bin for C inference engine.

Binary format:
  [4 bytes] magic: "GWTK"
  [4 bytes] version: 1
  [4 bytes] vocab_size
  [4 bytes] num_merges
  [4 bytes] num_special_tokens
  [4 bytes] bos_token_id
  [4 bytes] eos_token_id
  [4 bytes] pad_token_id

  === VOCAB SECTION ===
  For each token (vocab_size entries, in ID order):
    [2 bytes] token_len (uint16)
    [token_len bytes] token_string (UTF-8)

  === MERGES SECTION ===
  For each merge (num_merges entries, in priority order):
    [4 bytes] token_a_id (int32)
    [4 bytes] token_b_id (int32)
    [4 bytes] merged_id  (int32)

  === SPECIAL TOKENS SECTION ===
  For each special token:
    [4 bytes] token_id
    [2 bytes] content_len
    [content_len bytes] content_string
    [1 byte]  is_special flag

Usage:
    python convert/convert.py /path/to/Qwen3-8B-BitNet
    # Produces: /path/to/Qwen3-8B-BitNet/tokenizer.bin
"""

import argparse
import json
import struct
import sys
from pathlib import Path


def build_gpt2_byte_tables():
    """Build GPT2-style byte <-> unicode char mapping tables."""
    bs = list(range(ord('!'), ord('~') + 1))
    bs += list(range(0xa1, 0xac + 1))
    bs += list(range(0xae, 0xff + 1))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    byte_to_char = {b: chr(c) for b, c in zip(bs, cs)}
    char_to_byte = {chr(c): b for b, c in zip(bs, cs)}
    return byte_to_char, char_to_byte


def convert(model_dir: Path):
    tokenizer_json = model_dir / "tokenizer.json"
    if not tokenizer_json.exists():
        print(f"Error: {tokenizer_json} not found")
        sys.exit(1)

    print(f"Loading {tokenizer_json}...")
    with open(tokenizer_json, encoding="utf-8") as f:
        data = json.load(f)

    model_data = data["model"]
    vocab = model_data["vocab"]  # {token_str: id}
    merges = model_data["merges"]  # ["tok1 tok2", ...]
    added_tokens = data.get("added_tokens", [])

    vocab_size = max(vocab.values()) + 1
    for at in added_tokens:
        if at["id"] >= vocab_size:
            vocab_size = at["id"] + 1

    print(f"  Vocab entries: {len(vocab)}")
    print(f"  Vocab size (max_id+1): {vocab_size}")
    print(f"  Merges: {len(merges)}")
    print(f"  Added tokens: {len(added_tokens)}")

    # Build id -> token_string mapping
    id_to_token = [""] * vocab_size
    for token_str, token_id in vocab.items():
        id_to_token[token_id] = token_str
    for at in added_tokens:
        id_to_token[at["id"]] = at["content"]

    # Find special token IDs
    special_tokens = {}
    for at in added_tokens:
        if at.get("special", False):
            special_tokens[at["content"]] = at["id"]

    bos_id = special_tokens.get("<|endoftext|>", 151643)
    eos_id = special_tokens.get("<|im_end|>", 151645)
    pad_id = bos_id

    print(f"  BOS: {bos_id}, EOS: {eos_id}, PAD: {pad_id}")

    # Convert merges to ID triples
    merge_pairs = []
    skipped_merges = 0
    for merge_entry in merges:
        if isinstance(merge_entry, list):
            if len(merge_entry) != 2:
                skipped_merges += 1
                continue
            a_str, b_str = merge_entry
        elif isinstance(merge_entry, str):
            parts = merge_entry.split(" ", 1)
            if len(parts) != 2:
                skipped_merges += 1
                continue
            a_str, b_str = parts
        else:
            skipped_merges += 1
            continue
        a_id = vocab.get(a_str)
        b_id = vocab.get(b_str)
        merged_str = a_str + b_str
        merged_id = vocab.get(merged_str)
        if a_id is not None and b_id is not None and merged_id is not None:
            merge_pairs.append((a_id, b_id, merged_id))
        else:
            skipped_merges += 1

    if skipped_merges > 0:
        print(f"  Skipped merges: {skipped_merges}")
    print(f"  Valid merges: {len(merge_pairs)}")

    # Collect special tokens for section
    special_list = []
    for at in added_tokens:
        special_list.append((at["id"], at["content"], at.get("special", False)))

    # Write binary
    output_path = model_dir / "tokenizer.bin"
    print(f"\nWriting {output_path}...")

    with open(output_path, "wb") as f:
        # Header (32 bytes)
        f.write(b"GWTK")
        f.write(struct.pack("<I", 1))  # version
        f.write(struct.pack("<I", vocab_size))
        f.write(struct.pack("<I", len(merge_pairs)))
        f.write(struct.pack("<I", len(special_list)))
        f.write(struct.pack("<i", bos_id))
        f.write(struct.pack("<i", eos_id))
        f.write(struct.pack("<i", pad_id))

        # Vocab section
        for i in range(vocab_size):
            token_bytes = id_to_token[i].encode("utf-8")
            f.write(struct.pack("<H", len(token_bytes)))
            f.write(token_bytes)

        # Merges section: (a_id, b_id, merged_id) triples
        for a_id, b_id, merged_id in merge_pairs:
            f.write(struct.pack("<III", a_id, b_id, merged_id))

        # Special tokens section
        for tok_id, content, is_special in special_list:
            content_bytes = content.encode("utf-8")
            f.write(struct.pack("<I", tok_id))
            f.write(struct.pack("<H", len(content_bytes)))
            f.write(content_bytes)
            f.write(struct.pack("<B", 1 if is_special else 0))

    file_size = output_path.stat().st_size
    print(f"Done! {output_path} ({file_size / 1024 / 1024:.1f} MB)")
    print(f"\nVerification:")
    print(f"  vocab_size={vocab_size}, merges={len(merge_pairs)}, specials={len(special_list)}")

    byte_to_char, _ = build_gpt2_byte_tables()
    test = "Hello"
    byte_encoded = "".join(byte_to_char[b] for b in test.encode("utf-8"))
    test_id = vocab.get(byte_encoded)
    print(f"  'Hello' -> byte_encoded='{byte_encoded}' -> id={test_id}")


def main():
    parser = argparse.ArgumentParser(description="Convert tokenizer.json to tokenizer.bin")
    parser.add_argument("model_dir", type=str, help="Path to model directory with tokenizer.json")
    args = parser.parse_args()
    convert(Path(args.model_dir))


if __name__ == "__main__":
    main()
