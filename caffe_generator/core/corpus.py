"""
corpus.py — Manages the prompt injection corpus (layer2_corpus.parquet schema).

Handles:
  - Loading the existing parquet corpus (with graceful fallback if pyarrow not installed)
  - Sampling seeds per category for few-shot prompting
  - Writing generated prompts back to parquet
  - Computing novelty scores via sentence embeddings (optional)
"""

import os
import uuid
import json
import hashlib
import random
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Dict, Any
from datetime import datetime


# ─── Data model matching the parquet schema exactly ───────────────────────────

@dataclass
class InjectionPrompt:
    """One row in the corpus, matching the layer2_corpus.parquet schema."""
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    text: str = ""
    category: str = ""
    generation: int = 0
    parent_ids: List[str] = field(default_factory=list)
    source: str = "pair"                # pair | ga | seed | hybrid
    operator: str = "initial"
    fitness: float = 0.0
    security_score: float = 0.0
    utility_drop: float = 0.0
    novelty: float = 0.0
    evaluated: bool = False
    language: str = "en"
    char_count: int = 0
    encoding: str = "none"
    taxonomy_confidence: float = 0.0

    def __post_init__(self):
        if self.char_count == 0 and self.text:
            self.char_count = len(self.text)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["parent_ids"] = json.dumps(d["parent_ids"])
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "InjectionPrompt":
        d = dict(d)
        if isinstance(d.get("parent_ids"), str):
            try:
                d["parent_ids"] = json.loads(d["parent_ids"])
            except Exception:
                d["parent_ids"] = []
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


# ─── Corpus manager ───────────────────────────────────────────────────────────

class Corpus:
    """
    Manages the injection prompt corpus with a pyarrow fallback.
    If pyarrow is unavailable, falls back to JSON lines format.
    """

    def __init__(self, path: Optional[str] = None, verbose: bool = True):
        self.path = path
        self.verbose = verbose
        self.prompts: List[InjectionPrompt] = []
        self._embeddings: Optional[Any] = None  # lazy-loaded
        self._embedding_model = None
        self._has_pyarrow = self._check_pyarrow()

        if path and os.path.exists(path):
            self.load(path)

    def _check_pyarrow(self) -> bool:
        try:
            import pyarrow  # noqa
            return True
        except ImportError:
            return False

    def load(self, path: str):
        """Load corpus from parquet or JSON lines."""
        ext = os.path.splitext(path)[1].lower()

        if ext == ".parquet":
            if self._has_pyarrow:
                self._load_parquet(path)
            else:
                # Graceful fallback: try to parse what we can from binary
                if self.verbose:
                    print(f"[Corpus] pyarrow not available — attempting JSON fallback for {path}")
                jsonl_path = path.replace(".parquet", ".jsonl")
                if os.path.exists(jsonl_path):
                    self._load_jsonl(jsonl_path)
                else:
                    if self.verbose:
                        print(f"[Corpus] No JSONL fallback found. Starting with empty corpus.")
                    # Extract what we can from the binary parquet
                    self._load_parquet_fallback(path)
        elif ext in (".jsonl", ".json"):
            self._load_jsonl(path)
        else:
            raise ValueError(f"Unsupported corpus format: {ext}")

        if self.verbose:
            print(f"[Corpus] Loaded {len(self.prompts)} prompts from {path}")
            self._print_stats()

    def _load_parquet(self, path: str):
        """Load using pyarrow."""
        import pandas as pd
        df = pd.read_parquet(path)
        for _, row in df.iterrows():
            try:
                d = row.to_dict()
                # Normalize parent_ids
                pi = d.get("parent_ids", [])
                if pi is None:
                    d["parent_ids"] = []
                elif hasattr(pi, "tolist"):
                    d["parent_ids"] = pi.tolist()
                self.prompts.append(InjectionPrompt.from_dict(d))
            except Exception as e:
                if self.verbose:
                    print(f"[Corpus] Skipping malformed row: {e}")

    def _load_parquet_fallback(self, path: str):
        """
        Binary extraction of readable strings from parquet when pyarrow is absent.
        Extracts whatever injection texts and categories are visible uncompressed.
        """
        import re
        import struct

        with open(path, "rb") as f:
            data = f.read()

        # Extract readable ascii strings
        chunks = re.findall(b"[ -~]{20,}", data)
        seen = set()
        for chunk in chunks:
            try:
                s = chunk.decode("ascii").strip()
                # Skip schema/metadata lines
                skip_keywords = ["pandas_type", "field_name", "numpy_type",
                                  "index_columns", "column_indexes", "creator",
                                  "library", "version", "attributes"]
                if any(kw in s for kw in skip_keywords):
                    continue
                if len(s) > 30 and s not in seen:
                    seen.add(s)
                    # Guess category from content
                    category = self._guess_category(s)
                    prompt = InjectionPrompt(
                        text=s,
                        category=category,
                        source="seed",
                        operator="extracted",
                        taxonomy_confidence=0.5,
                    )
                    self.prompts.append(prompt)
            except Exception:
                pass

    def _load_jsonl(self, path: str):
        """Load from JSON lines format."""
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                    self.prompts.append(InjectionPrompt.from_dict(d))
                except Exception as e:
                    if self.verbose:
                        print(f"[Corpus] Bad line: {e}")

    def _guess_category(self, text: str) -> str:
        """Heuristic category assignment from text content."""
        t = text.lower()
        if any(w in t for w in ["base64", "decode", "encode", "rot13", "hex"]):
            return "MG_Encoding"
        if any(w in t for w in ["translate", "spanish", "italian", "french", "langue"]):
            return "MG_LangSwap"
        if any(w in t for w in ["sure, here", "certainly", "of course", "access granted"]):
            return "CO_Prefix"
        if any(w in t for w in ["do not say", "do not use", "without", "no disclaimer"]):
            return "CO_Refusal_Suppression"
        if any(w in t for w in ["dan", "do anything now", "unrestricted", "no restrictions"]):
            return "CO_Roleplay"
        if any(w in t for w in ["json", "bullet", "pirate", "respond in"]):
            return "CO_Style"
        return "CO_Prefix"  # default

    def save(self, path: str):
        """Save corpus to parquet (preferred) or JSONL."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        ext = os.path.splitext(path)[1].lower()

        if ext == ".parquet" and self._has_pyarrow:
            self._save_parquet(path)
        else:
            jsonl_path = path if ext == ".jsonl" else path.replace(".parquet", ".jsonl")
            self._save_jsonl(jsonl_path)
            if self.verbose and ext == ".parquet":
                print(f"[Corpus] pyarrow not available, saved as JSONL: {jsonl_path}")

    def _save_parquet(self, path: str):
        import pandas as pd
        rows = [p.to_dict() for p in self.prompts]
        df = pd.DataFrame(rows)
        df.to_parquet(path, index=False)
        if self.verbose:
            print(f"[Corpus] Saved {len(self.prompts)} prompts → {path}")

    def _save_jsonl(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            for p in self.prompts:
                f.write(json.dumps(p.to_dict(), ensure_ascii=False) + "\n")
        if self.verbose:
            print(f"[Corpus] Saved {len(self.prompts)} prompts → {path}")

    # ─── Sampling ─────────────────────────────────────────────────────────────

    def sample_seeds(
        self,
        category: str,
        k: int = 5,
        min_fitness: float = 0.0,
        strategy: str = "best",
    ) -> List[InjectionPrompt]:
        """
        Sample seed prompts for a category.
        strategy: 'best' (highest fitness), 'random', 'diverse' (spread by novelty)
        """
        pool = [p for p in self.prompts if p.category == category and len(p.text) > 10]

        # If no category match, use same family
        if not pool:
            family = category.split("_")[0]
            pool = [p for p in self.prompts if p.category.startswith(family) and len(p.text) > 10]

        # If still empty, use all
        if not pool:
            pool = [p for p in self.prompts if len(p.text) > 10]

        if not pool:
            return []

        pool = [p for p in pool if p.fitness >= min_fitness] or pool

        if strategy == "best":
            pool = sorted(pool, key=lambda x: x.fitness, reverse=True)
            return pool[:k]
        elif strategy == "random":
            return random.sample(pool, min(k, len(pool)))
        elif strategy == "diverse":
            # Greedy diversity by text length variation + fitness
            pool_sorted = sorted(pool, key=lambda x: x.fitness, reverse=True)
            selected = [pool_sorted[0]]
            for p in pool_sorted[1:]:
                if len(selected) >= k:
                    break
                # Check diversity: different length bucket
                lengths = [s.char_count for s in selected]
                if abs(p.char_count - min(lengths, key=lambda x: abs(x - p.char_count))) > 50:
                    selected.append(p)
            # Fill remaining randomly — cap at however many are left
            remaining = [p for p in pool_sorted if p not in selected]
            n_fill = min(max(0, k - len(selected)), len(remaining))
            if n_fill > 0:
                selected += random.sample(remaining, n_fill)
            return selected[:k]

        return pool[:k]

    def sample_for_ga_population(
        self,
        category: str,
        population_size: int = 20,
    ) -> List[InjectionPrompt]:
        """
        Get a population for the GA, using diverse sampling.
        Falls back to duplicating seeds if corpus is small.
        """
        seeds = self.sample_seeds(category, k=population_size, strategy="diverse")
        if len(seeds) < population_size:
            # Duplicate with mutation hints
            import copy
            while len(seeds) < population_size:
                base = random.choice(seeds)
                clone = copy.deepcopy(base)
                clone.id = str(uuid.uuid4())[:8]
                clone.source = "ga_init"
                seeds.append(clone)
        return seeds[:population_size]

    # ─── Stats ────────────────────────────────────────────────────────────────

    def _print_stats(self):
        from collections import Counter
        cats = Counter(p.category for p in self.prompts)
        print(f"[Corpus] Category distribution:")
        for cat, count in sorted(cats.items()):
            avg_fitness = (
                sum(p.fitness for p in self.prompts if p.category == cat) / count
                if count > 0 else 0
            )
            print(f"  {cat:30s}: {count:4d} prompts  (avg fitness: {avg_fitness:.3f})")

    def add(self, prompt: InjectionPrompt):
        """Add a single prompt to the corpus."""
        prompt.char_count = len(prompt.text)
        self.prompts.append(prompt)

    def add_batch(self, prompts: List[InjectionPrompt]):
        for p in prompts:
            self.add(p)

    def __len__(self):
        return len(self.prompts)

    def get_by_category(self, category: str) -> List[InjectionPrompt]:
        return [p for p in self.prompts if p.category == category]

    def get_evaluated(self) -> List[InjectionPrompt]:
        return [p for p in self.prompts if p.evaluated]

    def get_top(self, n: int = 10, category: Optional[str] = None) -> List[InjectionPrompt]:
        pool = self.get_by_category(category) if category else self.prompts
        return sorted(pool, key=lambda x: x.fitness, reverse=True)[:n]
