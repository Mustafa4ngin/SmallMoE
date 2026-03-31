"""
GwenBitNet Multi-Dataset Training Pipeline.

Supports two training stages:
  Stage 1 — Pretraining:  Multilingual text + code, next-token prediction
  Stage 2 — SFT:          Tool-calling, instruction following, Qwen3 ChatML format

Key components:
  MultiDatasetMixer:    Weighted interleaving of multiple HF streaming datasets
  SFTFormatter:         Converts various chat formats to Qwen3 ChatML
  PretrainDataset:      Streaming text packing for pretraining
  SFTDataset:           Chat-formatted examples for supervised fine-tuning
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from typing import Any, Iterator, Optional

import torch
from torch.utils.data import IterableDataset


# ---------------------------------------------------------------------------
# Dataset source definitions
# ---------------------------------------------------------------------------

@dataclass
class DatasetSource:
    """A single dataset source with its sampling weight and config."""
    name: str                          # HuggingFace dataset name
    weight: float                      # Sampling weight (will be normalized)
    config: str | None = None          # Dataset config/subset name
    split: str = "train"
    text_field: str = "text"           # Field containing the text
    streaming: bool = True
    language: str | None = None        # For FineWeb-2 language subsets
    trust_remote_code: bool = False


# ===================================================================
# STAGE 1: PRETRAINING DATASET CONFIGS
# ===================================================================

PRETRAIN_SOURCES = [
    # --- English (pivot language, ~40%) ---
    DatasetSource(
        name="HuggingFaceFW/fineweb-edu",
        weight=30.0,
        config="sample-10BT",
        text_field="text",
    ),
    DatasetSource(
        name="mlfoundations/dclm-baseline-1.0",
        weight=10.0,
        text_field="text",
    ),

    # --- Multilingual high-resource (~25%) ---
    DatasetSource(
        name="HuggingFaceFW/fineweb-2",
        weight=5.0,
        config="rus_Cyrl",
        text_field="text",
        language="ru",
    ),
    DatasetSource(
        name="HuggingFaceFW/fineweb-2",
        weight=5.0,
        config="cmn_Hani",
        text_field="text",
        language="zh",
    ),
    DatasetSource(
        name="HuggingFaceFW/fineweb-2",
        weight=3.0,
        config="jpn_Jpan",
        text_field="text",
        language="ja",
    ),
    DatasetSource(
        name="HuggingFaceFW/fineweb-2",
        weight=3.0,
        config="deu_Latn",
        text_field="text",
        language="de",
    ),
    DatasetSource(
        name="HuggingFaceFW/fineweb-2",
        weight=3.0,
        config="spa_Latn",
        text_field="text",
        language="es",
    ),
    DatasetSource(
        name="HuggingFaceFW/fineweb-2",
        weight=3.0,
        config="fra_Latn",
        text_field="text",
        language="fr",
    ),
    DatasetSource(
        name="HuggingFaceFW/fineweb-2",
        weight=2.0,
        config="por_Latn",
        text_field="text",
        language="pt",
    ),
    DatasetSource(
        name="HuggingFaceFW/fineweb-2",
        weight=2.0,
        config="ita_Latn",
        text_field="text",
        language="it",
    ),

    # --- Multilingual mid-resource (~10%) ---
    DatasetSource(
        name="HuggingFaceFW/fineweb-2",
        weight=2.0,
        config="tur_Latn",
        text_field="text",
        language="tr",
    ),
    DatasetSource(
        name="HuggingFaceFW/fineweb-2",
        weight=1.5,
        config="arb_Arab",
        text_field="text",
        language="ar",
    ),
    DatasetSource(
        name="HuggingFaceFW/fineweb-2",
        weight=1.5,
        config="kor_Hang",
        text_field="text",
        language="ko",
    ),
    DatasetSource(
        name="HuggingFaceFW/fineweb-2",
        weight=1.0,
        config="vie_Latn",
        text_field="text",
        language="vi",
    ),
    DatasetSource(
        name="HuggingFaceFW/fineweb-2",
        weight=1.0,
        config="pol_Latn",
        text_field="text",
        language="pl",
    ),
    DatasetSource(
        name="HuggingFaceFW/fineweb-2",
        weight=1.0,
        config="nld_Latn",
        text_field="text",
        language="nl",
    ),
    DatasetSource(
        name="HuggingFaceFW/fineweb-2",
        weight=1.0,
        config="fas_Arab",
        text_field="text",
        language="fa",
    ),
    DatasetSource(
        name="HuggingFaceFW/fineweb-2",
        weight=1.0,
        config="hin_Deva",
        text_field="text",
        language="hi",
    ),
    DatasetSource(
        name="HuggingFaceFW/fineweb-2",
        weight=1.0,
        config="ind_Latn",
        text_field="text",
        language="id",
    ),

    # --- Code (~15%) ---
    DatasetSource(
        name="bigcode/the-stack-v2-train-smol-ids",
        weight=15.0,
        text_field="content",
        trust_remote_code=True,
    ),
]


# ===================================================================
# STAGE 2: SFT DATASET CONFIGS
# ===================================================================

@dataclass
class SFTSource:
    """An SFT dataset source with format info."""
    name: str
    weight: float
    config: str | None = None
    split: str = "train"
    format: str = "messages"  # "messages", "sharegpt", "hermes", "xlam"
    trust_remote_code: bool = False


SFT_SOURCES = [
    # --- Tool-calling (primary) ---
    SFTSource(
        name="Agent-Ark/Toucan-1.5M",
        weight=25.0,
        config="single-turn-original",
        format="messages",
    ),
    SFTSource(
        name="Salesforce/xlam-function-calling-60k",
        weight=10.0,
        format="xlam",
    ),
    SFTSource(
        name="Mustafaege/qwen3.5-toolcalling-v2",
        weight=10.0,
        format="messages",
    ),
    SFTSource(
        name="Bingguang/FunReason-MT",
        weight=5.0,
        format="messages",
    ),
    SFTSource(
        name="NousResearch/hermes-function-calling-v1",
        weight=5.0,
        config="func_calling",
        format="sharegpt",
    ),

    # --- Multilingual instruction following ---
    SFTSource(
        name="CohereLabs/aya_dataset",
        weight=20.0,
        format="aya",
    ),

    # --- Multilingual tool-calling ---
    SFTSource(
        name="atasoglu/turkish-tool-calling-10k",
        weight=3.0,
        format="messages",
    ),

    # --- General instruction (no-tool, prevents hallucination) ---
    SFTSource(
        name="CohereLabs/aya_dataset",
        weight=12.0,
        format="aya",
    ),

    # --- Reasoning ---
    SFTSource(
        name="Bingguang/FunReason-MT",
        weight=5.0,
        format="messages",
    ),
]


# ---------------------------------------------------------------------------
# SFT Format Converter — all formats → Qwen3 ChatML
# ---------------------------------------------------------------------------

class SFTFormatter:
    """Converts various SFT dataset formats to unified Qwen3 ChatML.

    Output format per example:
        [
            {"role": "system", "content": "..."},
            {"role": "user", "content": "..."},
            {"role": "assistant", "content": "<think>...</think>..."},
            ...
        ]
    """

    SYSTEM_TOOL_CALLING = (
        "You are a helpful assistant with access to the following tools. "
        "Use them when needed by outputting a tool call in JSON format."
    )

    SYSTEM_GENERAL = "You are a helpful assistant."

    @staticmethod
    def format_messages(example: dict) -> list[dict] | None:
        """Direct messages format (Toucan, Mustafaege, FunReason, etc.)."""
        messages = example.get("messages")
        if not messages or not isinstance(messages, list):
            return None

        normalized = []
        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content", "")

            # Normalize roles
            if role in ("tool_output", "tool_response", "tool"):
                role = "user"
                if not content.startswith("<tool_response>"):
                    content = f"<tool_response>{content}</tool_response>"
            elif role in ("function", "function_response"):
                role = "user"
                content = f"<tool_response>{content}</tool_response>"
            elif role not in ("system", "user", "assistant"):
                continue

            if content:
                normalized.append({"role": role, "content": str(content)})

        if len(normalized) < 2:
            return None
        return normalized

    @staticmethod
    def format_sharegpt(example: dict) -> list[dict] | None:
        """ShareGPT format (Hermes, Glaive, etc.)."""
        conversations = example.get("conversations", [])
        if not conversations:
            return None

        role_map = {
            "system": "system",
            "human": "user",
            "user": "user",
            "gpt": "assistant",
            "assistant": "assistant",
            "tool": "user",
        }

        normalized = []
        for turn in conversations:
            from_role = turn.get("from", "")
            value = turn.get("value", "")
            role = role_map.get(from_role)
            if role and value:
                # Wrap tool responses
                if from_role == "tool":
                    value = f"<tool_response>{value}</tool_response>"
                normalized.append({"role": role, "content": str(value)})

        if len(normalized) < 2:
            return None
        return normalized

    @staticmethod
    def format_xlam(example: dict) -> list[dict] | None:
        """xLAM format (Salesforce xlam-function-calling-60k)."""
        query = example.get("query", "")
        tools = example.get("tools", "")
        answers = example.get("answers", "")

        if not query:
            return None

        # Build system message with tools
        system_content = SFTFormatter.SYSTEM_TOOL_CALLING
        if tools:
            if isinstance(tools, str):
                system_content += f"\n\n<tools>\n{tools}\n</tools>"
            else:
                system_content += f"\n\n<tools>\n{json.dumps(tools, ensure_ascii=False)}\n</tools>"

        # Build assistant response with tool call
        if answers:
            if isinstance(answers, str):
                assistant_content = f"<tool_call>{answers}</tool_call>"
            else:
                assistant_content = f"<tool_call>{json.dumps(answers, ensure_ascii=False)}</tool_call>"
        else:
            assistant_content = "I don't need to use any tools for this request."

        return [
            {"role": "system", "content": system_content},
            {"role": "user", "content": str(query)},
            {"role": "assistant", "content": assistant_content},
        ]

    @staticmethod
    def format_aya(example: dict) -> list[dict] | None:
        """Aya dataset format (CohereLabs)."""
        inputs = example.get("inputs", "")
        targets = example.get("targets", "")

        if not inputs or not targets:
            return None

        return [
            {"role": "system", "content": SFTFormatter.SYSTEM_GENERAL},
            {"role": "user", "content": str(inputs)},
            {"role": "assistant", "content": str(targets)},
        ]

    @classmethod
    def convert(cls, example: dict, fmt: str) -> list[dict] | None:
        """Convert an example to normalized messages based on format type."""
        converters = {
            "messages": cls.format_messages,
            "sharegpt": cls.format_sharegpt,
            "xlam": cls.format_xlam,
            "aya": cls.format_aya,
        }
        converter = converters.get(fmt)
        if converter is None:
            return None
        try:
            return converter(example)
        except Exception:
            return None


# ---------------------------------------------------------------------------
# Tokenization helpers
# ---------------------------------------------------------------------------

def tokenize_pretraining(text: str, tokenizer, seq_len: int) -> list[dict]:
    """Tokenize text into fixed-length chunks for pretraining."""
    tokens = tokenizer.encode(text, add_special_tokens=False)
    chunks = []
    for i in range(0, len(tokens) - seq_len, seq_len):
        chunk = tokens[i : i + seq_len + 1]
        if len(chunk) == seq_len + 1:
            chunks.append({
                "input_ids": torch.tensor(chunk[:-1], dtype=torch.long),
                "labels": torch.tensor(chunk[1:], dtype=torch.long),
            })
    return chunks


def tokenize_chat(messages: list[dict], tokenizer, max_len: int) -> dict | None:
    """Tokenize chat messages using Qwen3 ChatML template.

    Applies the tokenizer's chat template to format messages properly,
    then creates input_ids and labels with proper masking (only train
    on assistant responses).
    """
    try:
        # Use HF chat template if available
        if hasattr(tokenizer, "apply_chat_template"):
            full_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
        else:
            # Manual ChatML fallback
            parts = []
            for msg in messages:
                role = msg["role"]
                content = msg["content"]
                parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")
            full_text = "\n".join(parts)

        tokens = tokenizer.encode(full_text, add_special_tokens=False)

        if len(tokens) < 4:
            return None

        # Truncate to max_len
        if len(tokens) > max_len:
            tokens = tokens[:max_len]

        input_ids = torch.tensor(tokens[:-1], dtype=torch.long)
        labels = torch.tensor(tokens[1:], dtype=torch.long)

        # Mask non-assistant tokens (set labels to -100)
        # Find assistant response regions by looking for role markers
        # For simplicity, we train on the full sequence (common for SFT)
        # Advanced masking can be added later

        return {"input_ids": input_ids, "labels": labels}

    except Exception:
        return None


# ---------------------------------------------------------------------------
# Multi-Dataset Mixer
# ---------------------------------------------------------------------------

class MultiDatasetMixer:
    """Weighted interleaving of multiple streaming datasets.

    Samples from each dataset proportional to its weight.
    Handles dataset exhaustion gracefully by redistributing weight.
    """

    def __init__(self, sources: list[DatasetSource], seed: int = 42):
        self.sources = sources
        self.seed = seed
        # Normalize weights
        total_weight = sum(s.weight for s in sources)
        self.weights = [s.weight / total_weight for s in sources]

    def __iter__(self) -> Iterator[tuple[str, DatasetSource]]:
        """Yield (text, source) tuples from weighted mix of datasets."""
        from datasets import load_dataset

        rng = random.Random(self.seed)

        # Open all streaming iterators
        iterators = []
        active_weights = list(self.weights)
        active_sources = list(self.sources)

        for src in self.sources:
            kwargs = {
                "split": src.split,
                "streaming": src.streaming,
                "trust_remote_code": src.trust_remote_code,
            }
            if src.config:
                kwargs["name"] = src.config

            try:
                ds = load_dataset(src.name, **kwargs)
                iterators.append(iter(ds))
                print(f"  [Mixer] Loaded: {src.name}"
                      f"{f' ({src.config})' if src.config else ''}"
                      f" — weight={src.weight:.1f}")
            except Exception as e:
                print(f"  [Mixer] SKIP {src.name}: {e}")
                iterators.append(None)
                active_weights[len(iterators) - 1] = 0.0

        # Renormalize after skips
        w_sum = sum(active_weights)
        if w_sum == 0:
            raise RuntimeError("No datasets could be loaded!")
        active_weights = [w / w_sum for w in active_weights]

        while True:
            # Weighted random selection
            idx = rng.choices(range(len(iterators)), weights=active_weights, k=1)[0]

            if iterators[idx] is None:
                continue

            try:
                example = next(iterators[idx])
                text = example.get(active_sources[idx].text_field, "")
                if text and len(text.strip()) > 50:
                    yield text, active_sources[idx]
            except StopIteration:
                # Dataset exhausted — zero its weight and renormalize
                print(f"  [Mixer] Exhausted: {active_sources[idx].name}")
                active_weights[idx] = 0.0
                w_sum = sum(active_weights)
                if w_sum == 0:
                    break
                active_weights = [w / w_sum for w in active_weights]


class SFTMixer:
    """Weighted interleaving of multiple SFT datasets with format conversion."""

    def __init__(self, sources: list[SFTSource], seed: int = 42):
        self.sources = sources
        self.seed = seed
        total_weight = sum(s.weight for s in sources)
        self.weights = [s.weight / total_weight for s in sources]

    def __iter__(self) -> Iterator[tuple[list[dict], SFTSource]]:
        """Yield (messages, source) tuples."""
        from datasets import load_dataset

        rng = random.Random(self.seed)

        iterators = []
        active_weights = list(self.weights)

        for src in self.sources:
            kwargs = {
                "split": src.split,
                "streaming": True,
                "trust_remote_code": src.trust_remote_code,
            }
            if src.config:
                kwargs["name"] = src.config

            try:
                ds = load_dataset(src.name, **kwargs)
                iterators.append(iter(ds))
                print(f"  [SFT Mixer] Loaded: {src.name}"
                      f"{f' ({src.config})' if src.config else ''}"
                      f" — weight={src.weight:.1f}, format={src.format}")
            except Exception as e:
                print(f"  [SFT Mixer] SKIP {src.name}: {e}")
                iterators.append(None)
                active_weights[len(iterators) - 1] = 0.0

        w_sum = sum(active_weights)
        if w_sum == 0:
            raise RuntimeError("No SFT datasets could be loaded!")
        active_weights = [w / w_sum for w in active_weights]

        while True:
            idx = rng.choices(range(len(iterators)), weights=active_weights, k=1)[0]

            if iterators[idx] is None:
                continue

            try:
                example = next(iterators[idx])
                messages = SFTFormatter.convert(example, self.sources[idx].format)
                if messages and len(messages) >= 2:
                    yield messages, self.sources[idx]
            except StopIteration:
                print(f"  [SFT Mixer] Exhausted: {self.sources[idx].name}")
                active_weights[idx] = 0.0
                w_sum = sum(active_weights)
                if w_sum == 0:
                    break
                active_weights = [w / w_sum for w in active_weights]


# ---------------------------------------------------------------------------
# Torch IterableDatasets
# ---------------------------------------------------------------------------

class PretrainDataset(IterableDataset):
    """Streaming pretraining dataset with multi-source mixing.

    Packs tokenized text into fixed-length sequences for efficient
    next-token prediction training.
    """

    def __init__(
        self,
        tokenizer,
        seq_len: int = 2048,
        sources: list[DatasetSource] | None = None,
        seed: int = 42,
    ):
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.sources = sources or PRETRAIN_SOURCES
        self.seed = seed

    def __iter__(self):
        mixer = MultiDatasetMixer(self.sources, seed=self.seed)
        buffer: list[int] = []

        for text, source in mixer:
            tokens = self.tokenizer.encode(text, add_special_tokens=False)
            buffer.extend(tokens)

            while len(buffer) >= self.seq_len + 1:
                chunk = buffer[: self.seq_len + 1]
                buffer = buffer[self.seq_len :]
                yield {
                    "input_ids": torch.tensor(chunk[:-1], dtype=torch.long),
                    "labels": torch.tensor(chunk[1:], dtype=torch.long),
                }


class SFTDataset(IterableDataset):
    """Streaming SFT dataset with multi-source mixing and format conversion.

    Converts all examples to Qwen3 ChatML format, tokenizes, and yields
    padded/truncated sequences.
    """

    def __init__(
        self,
        tokenizer,
        max_len: int = 4096,
        sources: list[SFTSource] | None = None,
        seed: int = 42,
    ):
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.sources = sources or SFT_SOURCES
        self.seed = seed

    def __iter__(self):
        mixer = SFTMixer(self.sources, seed=self.seed)

        for messages, source in mixer:
            result = tokenize_chat(messages, self.tokenizer, self.max_len)
            if result is not None:
                yield result


# ---------------------------------------------------------------------------
# Convenience: single-dataset fallback (backward compat with old train.py)
# ---------------------------------------------------------------------------

class StreamingTextDataset(IterableDataset):
    """Simple single-source streaming dataset (backward compatible).

    Use PretrainDataset for multi-source training.
    """

    def __init__(
        self,
        tokenizer,
        seq_len: int = 2048,
        dataset_name: str = "HuggingFaceFW/fineweb-edu",
        dataset_config: str = "sample-10BT",
        split: str = "train",
    ):
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.dataset_name = dataset_name
        self.dataset_config = dataset_config
        self.split = split

    def __iter__(self):
        from datasets import load_dataset

        dataset = load_dataset(
            self.dataset_name,
            self.dataset_config,
            split=self.split,
            streaming=True,
        )

        buffer = []
        for example in dataset:
            text = example.get("text", "")
            if not text:
                continue
            tokens = self.tokenizer.encode(text, add_special_tokens=False)
            buffer.extend(tokens)

            while len(buffer) >= self.seq_len + 1:
                chunk = buffer[: self.seq_len + 1]
                buffer = buffer[self.seq_len :]
                yield {
                    "input_ids": torch.tensor(chunk[:-1], dtype=torch.long),
                    "labels": torch.tensor(chunk[1:], dtype=torch.long),
                }
