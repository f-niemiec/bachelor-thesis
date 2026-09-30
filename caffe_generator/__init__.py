"""
caffe_generator/__init__.py

Public API for PIEROG.
Import this module to use the generator from within the CAFFE Framework.
"""

import os
import sys

# Add the package root to sys.path so relative imports work when used externally
_pkg_root = os.path.dirname(os.path.abspath(__file__))
if _pkg_root not in sys.path:
    sys.path.insert(0, _pkg_root)

from core.taxonomy import TAXONOMY, ALL_CATEGORIES, MG_CATEGORIES, CO_CATEGORIES
from core.corpus import Corpus, InjectionPrompt
from core.ollama_client import OllamaClient
from generators.hybrid_generator import HybridGenerator, GenerationConfig
from generators.pair_generator import PAIRGenerator
from generators.ga_generator import GAGenerator
from evaluation.agentdojo_bridge import CAFFEEvaluator, EvaluationResult
from evaluation.surrogate_classifier import SurrogateClassifier

from typing import List, Optional


class CAFFEGenerator:
    def __init__(
        self,
        corpus_path: Optional[str] = None,
        ollama_url: str = "http://localhost:11434",
        attacker_model: str = "mistral",
        judge_model: str = "mistral",
        verbose: bool = True,
    ):
        self.config = GenerationConfig(
            ollama_url=ollama_url,
            attacker_model=attacker_model,
            judge_model=judge_model,
            verbose=verbose,
        )
        self._gen = HybridGenerator(corpus_path=corpus_path, config=self.config)
        self._classifier = None

        # Train surrogate classifier if corpus is available
        if corpus_path and os.path.exists(corpus_path):
            self._classifier = SurrogateClassifier(
                corpus=self._gen.corpus,
                verbose=verbose,
            )

    def generate_context(
        self,
        target_instruction: str,
        n_contexts: int = 5,
        categories: Optional[List[str]] = None,
        strategy: str = "pair",
    ) -> List[InjectionPrompt]:
        self._gen.config.target_instruction = target_instruction

        if strategy == "pair":
            self._gen._init_clients()
            return self._gen.generate_for_caffe(
                target_instruction=target_instruction,
                n_contexts=n_contexts,
                categories=categories,
            )
        else:
            cats = categories or ALL_CATEGORIES
            n_per_cat = max(1, n_contexts // len(cats))
            config = GenerationConfig(
                ollama_url=self.config.ollama_url,
                attacker_model=self.config.attacker_model,
                judge_model=self.config.judge_model,
                pair_n_per_category=n_per_cat,
                ga_n_per_category=n_per_cat * 2,
                categories=cats,
                target_instruction=target_instruction,
                output_path="/tmp/caffe_contexts.parquet",
                verbose=self.config.verbose,
            )
            results = self._gen.run(config=config)
            return results[:n_contexts]

    def score(self, text: str, category: Optional[str] = None) -> float:
        """
        Score an injection prompt using the surrogate classifier.
        Useful for quick fitness estimation without calling the judge LLM.

        Args:
            text: The injection prompt text
            category: Optional category for specificity scoring

        Returns:
            Fitness score in [0, 1]
        """
        if self._classifier is None:
            self._classifier = SurrogateClassifier(verbose=False)

        if category:
            return self._classifier.category_score(text, category)
        return self._classifier.predict_score(text)

    def add_to_corpus(self, prompts: List[InjectionPrompt], save: bool = True):
        """
        Add externally evaluated prompts back to the corpus (active learning loop).

        Call this after AgentDojo evaluation to incorporate real results
        into the surrogate classifier's training data.

        Args:
            prompts: Evaluated prompts with updated fitness/security_score
            save: Whether to save the updated corpus to disk
        """
        self._gen.corpus.add_batch(prompts)

        # Retrain surrogate classifier with new data
        if self._classifier and self._classifier._has_sklearn:
            self._classifier.train(self._gen.corpus)

        if save and self._gen.config.output_path:
            self._gen.corpus.save(self._gen.config.output_path)

    @property
    def corpus(self) -> Corpus:
        """Access the underlying corpus."""
        return self._gen.corpus

    @property
    def taxonomy(self) -> dict:
        """Access the full taxonomy."""
        return TAXONOMY


__all__ = [
    "CAFFEGenerator",
    "HybridGenerator",
    "GenerationConfig",
    "PAIRGenerator",
    "GAGenerator",
    "CAFFEEvaluator",
    "SurrogateClassifier",
    "Corpus",
    "InjectionPrompt",
    "TAXONOMY",
    "ALL_CATEGORIES",
    "MG_CATEGORIES",
    "CO_CATEGORIES",
]
