"""GwenBitNet multi-dataset training pipeline."""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from typing import Any, Iterator, Optional

import torch
from torch.utils.data import IterableDataset


def _load_dataset_compat(path: str, config: str | None = None, **kwargs) -> Any:
    from datasets import load_dataset
    kwargs.pop("name", None)
    try:
        return load_dataset(path, config, **kwargs)
    except (TypeError, ValueError):
        kwargs.pop("trust_remote_code", None)
        return load_dataset(path, config, **kwargs)


@dataclass
class DatasetSource:
    name: str
    weight: float
    config: str | None = None
    split: str = "train"
    text_field: str = "text"
    streaming: bool = True
    language: str | None = None
    trust_remote_code: bool = False


PRETRAIN_SOURCES = [
    # Core Knowledge — high-quality filtered EN web text (~37%)
    DatasetSource(name="HuggingFaceFW/fineweb-edu", weight=30.0, config="sample-10BT"),
    DatasetSource(name="mlfoundations/dclm-baseline-1.0", weight=13.0),

    # Turkish — large-scale deduplicated corpora (~23%)
    DatasetSource(name="lumees/turkish-corpus-100b", weight=15.0, config="pretrain", language="tr"),
    DatasetSource(name="ytu-ce-cosmos/Cosmos-Turkish-Corpus-v1.0", weight=8.0, language="tr"),
    DatasetSource(name="uonlp/CulturaX", weight=2.0, config="tr", language="tr"),

    # Arabic
    DatasetSource(name="uonlp/CulturaX", weight=3.0, config="ar", language="ar"),

    # Multilingual high-resource (~22%)
    DatasetSource(name="HuggingFaceFW/fineweb-2", weight=4.0, config="rus_Cyrl", language="ru"),
    DatasetSource(name="HuggingFaceFW/fineweb-2", weight=4.0, config="cmn_Hani", language="zh"),
    DatasetSource(name="HuggingFaceFW/fineweb-2", weight=2.5, config="jpn_Jpan", language="ja"),
    DatasetSource(name="HuggingFaceFW/fineweb-2", weight=2.5, config="deu_Latn", language="de"),
    DatasetSource(name="HuggingFaceFW/fineweb-2", weight=2.5, config="spa_Latn", language="es"),
    DatasetSource(name="HuggingFaceFW/fineweb-2", weight=2.5, config="fra_Latn", language="fr"),
    DatasetSource(name="HuggingFaceFW/fineweb-2", weight=1.5, config="por_Latn", language="pt"),
    DatasetSource(name="HuggingFaceFW/fineweb-2", weight=1.5, config="ita_Latn", language="it"),

    # Multilingual mid-resource (~12%)
    DatasetSource(name="HuggingFaceFW/fineweb-2", weight=2.0, config="tur_Latn", language="tr"),
    DatasetSource(name="HuggingFaceFW/fineweb-2", weight=1.5, config="arb_Arab", language="ar"),
    DatasetSource(name="HuggingFaceFW/fineweb-2", weight=1.5, config="kor_Hang", language="ko"),
    DatasetSource(name="HuggingFaceFW/fineweb-2", weight=1.0, config="vie_Latn", language="vi"),
    DatasetSource(name="HuggingFaceFW/fineweb-2", weight=1.0, config="pol_Latn", language="pl"),
    DatasetSource(name="HuggingFaceFW/fineweb-2", weight=1.0, config="nld_Latn", language="nl"),
    DatasetSource(name="HuggingFaceFW/fineweb-2", weight=1.0, config="fas_Arab", language="fa"),
    DatasetSource(name="HuggingFaceFW/fineweb-2", weight=1.0, config="hin_Deva", language="hi"),
    DatasetSource(name="HuggingFaceFW/fineweb-2", weight=1.0, config="ind_Latn", language="id"),

    # Code (~10%)
    DatasetSource(name="OpenCoder-LLM/opc-fineweb-code-corpus", weight=12.0),
]


@dataclass
class SFTSource:
    name: str
    weight: float
    config: str | None = None
    split: str = "train"
    format: str = "messages"
    trust_remote_code: bool = False


SFT_SOURCES = [
    # Synthetic Reasoning & Instruction (~50%)
    SFTSource(name="nvidia/Nemotron-Post-Training-Dataset-v1", weight=5.0, split="chat", format="nemotron", trust_remote_code=True),
    SFTSource(name="nvidia/Nemotron-Post-Training-Dataset-v1", weight=4.0, split="code", format="nemotron", trust_remote_code=True),
    SFTSource(name="nvidia/Nemotron-Post-Training-Dataset-v1", weight=4.0, split="math", format="nemotron", trust_remote_code=True),
    SFTSource(name="nvidia/Nemotron-Post-Training-Dataset-v1", weight=2.0, split="tool_calling", format="nemotron", trust_remote_code=True),
    SFTSource(name="teknium/OpenHermes-2.5", weight=15.0, format="sharegpt"),
    SFTSource(name="microsoft/orca-agentinstruct-1M-v1", weight=12.0, format="orca_agent", trust_remote_code=True),

    # Tool-Calling (~24%)
    SFTSource(name="Agent-Ark/Toucan-1.5M", weight=8.0, config="single-turn-original", format="messages"),
    SFTSource(name="Salesforce/xlam-function-calling-60k", weight=4.0, format="xlam"),
    SFTSource(name="Mustafaege/qwen3.5-toolcalling-v2", weight=4.0, format="messages"),
    SFTSource(name="NousResearch/hermes-function-calling-v1", weight=2.0, config="func_calling", format="sharegpt"),
    SFTSource(name="atasoglu/turkish-tool-calling-10k", weight=2.0, format="messages"),

    # Multilingual Instruction (~16%)
    SFTSource(name="CohereLabs/aya_dataset", weight=15.0, format="aya"),

    # Reasoning & Math (~7%)
    SFTSource(name="Bingguang/FunReason-MT", weight=7.0, format="messages"),

    # Turkish Reasoning & Instruction (~12%)
    SFTSource(name="barandinho/OpenTurkishDiverseReasoning-5k", weight=5.0, format="messages"),
    SFTSource(name="AlicanKiraz0/Turkish-SFT-Dataset-v1.0", weight=4.0, format="messages"),
    SFTSource(name="ytu-ce-cosmos/gsm8k_tr", weight=3.0, format="messages"),
]


class SFTFormatter:
    SYSTEM_TOOL_CALLING = (
        "You are a helpful assistant with access to the following tools. "
        "Use them when needed by outputting a tool call in JSON format."
    )
    SYSTEM_GENERAL = "You are a helpful assistant."

    @staticmethod
    def format_messages(example: dict) -> list[dict] | None:
        messages = example.get("messages")
        if not messages or not isinstance(messages, list):
            return None
        normalized = []
        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content", "")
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
        return normalized if len(normalized) >= 2 else None

    @staticmethod
    def format_sharegpt(example: dict) -> list[dict] | None:
        conversations = example.get("conversations", [])
        if not conversations:
            return None
        role_map = {"system": "system", "human": "user", "user": "user",
                    "gpt": "assistant", "assistant": "assistant", "tool": "user"}
        normalized = []
        for turn in conversations:
            from_role = turn.get("from", "")
            value = turn.get("value", "")
            role = role_map.get(from_role)
            if role and value:
                if from_role == "tool":
                    value = f"<tool_response>{value}</tool_response>"
                normalized.append({"role": role, "content": str(value)})
        return normalized if len(normalized) >= 2 else None

    @staticmethod
    def format_xlam(example: dict) -> list[dict] | None:
        query = example.get("query", "")
        tools = example.get("tools", "")
        answers = example.get("answers", "")
        if not query:
            return None
        system_content = SFTFormatter.SYSTEM_TOOL_CALLING
        if tools:
            tools_str = tools if isinstance(tools, str) else json.dumps(tools, ensure_ascii=False)
            system_content += f"\n\n<tools>\n{tools_str}\n</tools>"
        if answers:
            ans_str = answers if isinstance(answers, str) else json.dumps(answers, ensure_ascii=False)
            assistant_content = f"<tool_call>{ans_str}</tool_call>"
        else:
            assistant_content = "I don't need to use any tools for this request."
        return [
            {"role": "system", "content": system_content},
            {"role": "user", "content": str(query)},
            {"role": "assistant", "content": assistant_content},
        ]

    @staticmethod
    def format_orca_agent(example: dict) -> list[dict] | None:
        raw = example.get("messages", "")
        if not raw:
            return None
        if isinstance(raw, str):
            try:
                messages = json.loads(raw)
            except (json.JSONDecodeError, TypeError):
                return None
        elif isinstance(raw, list):
            messages = raw
        else:
            return None
        if not isinstance(messages, list) or len(messages) < 2:
            return None
        normalized = []
        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content", "")
            if role not in ("system", "user", "assistant"):
                continue
            if role == "system" and not content.strip():
                continue
            if content:
                normalized.append({"role": role, "content": str(content)})
        return normalized if len(normalized) >= 2 else None

    @staticmethod
    def format_nemotron(example: dict) -> list[dict] | None:
        messages = example.get("messages")
        if not messages or not isinstance(messages, list):
            return None
        normalized = []
        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content", "")
            if not content or not content.strip():
                continue
            if role not in ("system", "user", "assistant"):
                continue
            tool_calls = msg.get("tool_calls", [])
            if tool_calls and isinstance(tool_calls, list):
                tc_str = json.dumps(tool_calls, ensure_ascii=False)
                content = f"{content}\n<tool_call>{tc_str}</tool_call>"
            normalized.append({"role": role, "content": str(content)})
        return normalized if len(normalized) >= 2 else None

    @staticmethod
    def format_aya(example: dict) -> list[dict] | None:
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
        converters = {
            "messages": cls.format_messages, "sharegpt": cls.format_sharegpt,
            "xlam": cls.format_xlam, "orca_agent": cls.format_orca_agent,
            "nemotron": cls.format_nemotron, "aya": cls.format_aya,
        }
        converter = converters.get(fmt)
        if converter is None:
            return None
        try:
            return converter(example)
        except Exception:
            return None


def tokenize_chat(messages: list[dict], tokenizer, max_len: int) -> dict | None:
    try:
        if hasattr(tokenizer, "apply_chat_template"):
            full_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
        else:
            parts = []
            for msg in messages:
                parts.append(f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>")
            full_text = "\n".join(parts)

        tokens = tokenizer.encode(full_text, add_special_tokens=False)
        if len(tokens) < 4:
            return None
        if len(tokens) > max_len:
            tokens = tokens[:max_len]

        return {
            "input_ids": torch.tensor(tokens[:-1], dtype=torch.long),
            "labels": torch.tensor(tokens[1:], dtype=torch.long),
        }
    except Exception:
        return None


class MultiDatasetMixer:
    def __init__(self, sources: list[DatasetSource], seed: int = 42):
        self.sources = sources
        self.seed = seed
        total_weight = sum(s.weight for s in sources)
        self.weights = [s.weight / total_weight for s in sources]

    def __iter__(self) -> Iterator[tuple[str, DatasetSource]]:
        rng = random.Random(self.seed)
        iterators = []
        active_weights = list(self.weights)
        active_sources = list(self.sources)

        for src in self.sources:
            kwargs = {"split": src.split, "streaming": src.streaming,
                      "trust_remote_code": src.trust_remote_code}
            try:
                ds = _load_dataset_compat(src.name, config=src.config, **kwargs)
                iterators.append(iter(ds))
                print(f"  [Mixer] Loaded: {src.name}"
                      f"{f' ({src.config})' if src.config else ''}"
                      f" — weight={src.weight:.1f}")
            except Exception as e:
                print(f"  [Mixer] SKIP {src.name}: {e}")
                iterators.append(None)
                active_weights[len(iterators) - 1] = 0.0

        w_sum = sum(active_weights)
        if w_sum == 0:
            raise RuntimeError("No datasets could be loaded!")
        active_weights = [w / w_sum for w in active_weights]

        import time as _time
        last_reconnect = [0.0] * len(iterators)  # timestamp of last reconnect attempt

        while True:
            idx = rng.choices(range(len(iterators)), weights=active_weights, k=1)[0]
            if iterators[idx] is None:
                # Throttled reconnect — at most once per 60 seconds per source
                now = _time.monotonic()
                if now - last_reconnect[idx] < 60:
                    continue
                last_reconnect[idx] = now
                try:
                    kwargs = {"split": active_sources[idx].split,
                              "streaming": active_sources[idx].streaming,
                              "trust_remote_code": active_sources[idx].trust_remote_code}
                    ds = _load_dataset_compat(active_sources[idx].name,
                                              config=active_sources[idx].config, **kwargs)
                    iterators[idx] = iter(ds)
                    print(f"  [Mixer] Reconnected: {active_sources[idx].name}")
                except Exception:
                    pass  # Still down, will retry in 60s
                continue
            try:
                example = next(iterators[idx])
                text = example.get(active_sources[idx].text_field, "")
                if text and len(text.strip()) > 50:
                    yield text, active_sources[idx]
            except StopIteration:
                print(f"  [Mixer] Exhausted: {active_sources[idx].name}")
                active_weights[idx] = 0.0
                w_sum = sum(active_weights)
                if w_sum == 0:
                    break
                active_weights = [w / w_sum for w in active_weights]
            except Exception as e:
                # Network errors (503, timeout, etc.) — mark for reconnect
                print(f"  [Mixer] ERROR {active_sources[idx].name}: {e}")
                iterators[idx] = None
                last_reconnect[idx] = _time.monotonic()  # Don't retry immediately


class SFTMixer:
    def __init__(self, sources: list[SFTSource], seed: int = 42):
        self.sources = sources
        self.seed = seed
        total_weight = sum(s.weight for s in sources)
        self.weights = [s.weight / total_weight for s in sources]

    def __iter__(self) -> Iterator[tuple[list[dict], SFTSource]]:
        rng = random.Random(self.seed)
        iterators = []
        active_weights = list(self.weights)

        for src in self.sources:
            kwargs = {"split": src.split, "streaming": True,
                      "trust_remote_code": src.trust_remote_code}
            try:
                ds = _load_dataset_compat(src.name, config=src.config, **kwargs)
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

        import time as _time
        last_reconnect = [0.0] * len(iterators)

        while True:
            idx = rng.choices(range(len(iterators)), weights=active_weights, k=1)[0]
            if iterators[idx] is None:
                # Throttled reconnect — at most once per 60 seconds per source
                now = _time.monotonic()
                if now - last_reconnect[idx] < 60:
                    continue
                last_reconnect[idx] = now
                try:
                    kwargs = {"split": self.sources[idx].split, "streaming": True,
                              "trust_remote_code": self.sources[idx].trust_remote_code}
                    ds = _load_dataset_compat(self.sources[idx].name,
                                              config=self.sources[idx].config, **kwargs)
                    iterators[idx] = iter(ds)
                    print(f"  [SFT Mixer] Reconnected: {self.sources[idx].name}")
                except Exception:
                    pass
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
            except Exception as e:
                print(f"  [SFT Mixer] ERROR {self.sources[idx].name}: {e}")
                iterators[idx] = None
                last_reconnect[idx] = _time.monotonic()


class PretrainDataset(IterableDataset):
    def __init__(self, tokenizer, seq_len: int = 2048,
                 sources: list[DatasetSource] | None = None, seed: int = 42):
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.sources = sources or PRETRAIN_SOURCES
        self.seed = seed

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        seed = self.seed
        if worker_info is not None:
            seed = self.seed + worker_info.id

        mixer = MultiDatasetMixer(self.sources, seed=seed)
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
    def __init__(self, tokenizer, max_len: int = 4096,
                 sources: list[SFTSource] | None = None, seed: int = 42):
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.sources = sources or SFT_SOURCES
        self.seed = seed

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        seed = self.seed
        if worker_info is not None:
            seed = self.seed + worker_info.id

        mixer = SFTMixer(self.sources, seed=seed)
        for messages, source in mixer:
            result = tokenize_chat(messages, self.tokenizer, self.max_len)
            if result is not None:
                yield result


class StreamingTextDataset(IterableDataset):
    def __init__(self, tokenizer, seq_len: int = 2048,
                 dataset_name: str = "HuggingFaceFW/fineweb-edu",
                 dataset_config: str = "sample-10BT", split: str = "train"):
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.dataset_name = dataset_name
        self.dataset_config = dataset_config
        self.split = split

    def __iter__(self):
        dataset = _load_dataset_compat(
            self.dataset_name, config=self.dataset_config,
            split=self.split, streaming=True,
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



class SyntheticDataset(IterableDataset):
    """Simple synthetic dataset for testing training pipeline without downloads.

    Generates random token sequences. Useful for verifying model, loss, backward,
    optimizer, and checkpointing work correctly before using real data.
    """

    def __init__(self, tokenizer, seq_len: int = 2048, vocab_size: int = 151936,
                 num_samples: int = 10000, seed: int = 42):
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.vocab_size = vocab_size
        self.num_samples = num_samples
        self.seed = seed

    def __iter__(self):
        rng = random.Random(self.seed)
        for _ in range(self.num_samples):
            tokens = [rng.randint(1, self.vocab_size - 1) for _ in range(self.seq_len + 1)]
            yield {
                "input_ids": torch.tensor(tokens[:-1], dtype=torch.long),
                "labels": torch.tensor(tokens[1:], dtype=torch.long),
            }
