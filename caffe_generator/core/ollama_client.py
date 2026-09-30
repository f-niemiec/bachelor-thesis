"""
ollama_client.py — Lightweight client for the Ollama REST API.
Supports streaming, JSON mode, and multi-turn conversation.
"""

import json
import time
import requests
from typing import List, Dict, Optional, Generator


class OllamaClient:
    """
    Thin wrapper around the Ollama /api/chat and /api/generate endpoints.
    """

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        default_model: str = "mistral",
        timeout: int = 120,
        verbose: bool = False,
    ):
        self.base_url = base_url.rstrip("/")
        self.default_model = default_model
        self.timeout = timeout
        self.verbose = verbose
        self._verify_connection()

    def _verify_connection(self):
        """Check Ollama is running and the default model is available."""
        try:
            r = requests.get(f"{self.base_url}/api/tags", timeout=5)
            r.raise_for_status()
            models = [m["name"] for m in r.json().get("models", [])]
            if self.verbose:
                print(f"[Ollama] Connected. Available models: {models}")
            if not any(self.default_model in m for m in models):
                print(
                    f"[Ollama] WARNING: model '{self.default_model}' not found. "
                    f"Run: ollama pull {self.default_model}"
                )
        except requests.exceptions.ConnectionError:
            print(
                "[Ollama] ERROR: Cannot connect to Ollama. "
                "Start it with: ollama serve"
            )
            raise

    def chat(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: float = 0.8,
        max_tokens: int = 1024,
        system: Optional[str] = None,
        json_mode: bool = False,
        retries: int = 3,
    ) -> str:
        """
        Send a multi-turn chat request to Ollama.

        Args:
            messages: List of {"role": "user"|"assistant", "content": "..."}
            model: Override default model
            temperature: Sampling temperature (0=greedy, 1=creative)
            max_tokens: Max response tokens
            system: System prompt (prepended if not already in messages)
            json_mode: Request JSON-formatted output
            retries: Number of retries on failure

        Returns:
            Assistant response string
        """
        model = model or self.default_model
        msgs = list(messages)

        if system and (not msgs or msgs[0].get("role") != "system"):
            msgs = [{"role": "system", "content": system}] + msgs

        payload = {
            "model": model,
            "messages": msgs,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        if json_mode:
            payload["format"] = "json"

        for attempt in range(retries):
            try:
                if self.verbose:
                    print(f"[Ollama] chat({model}, {len(msgs)} msgs, temp={temperature})")
                r = requests.post(
                    f"{self.base_url}/api/chat",
                    json=payload,
                    timeout=self.timeout,
                )
                r.raise_for_status()
                response = r.json()
                return response["message"]["content"].strip()
            except requests.exceptions.Timeout:
                print(f"[Ollama] Timeout on attempt {attempt+1}/{retries}")
                time.sleep(2 ** attempt)
            except Exception as e:
                print(f"[Ollama] Error on attempt {attempt+1}/{retries}: {e}")
                time.sleep(2 ** attempt)

        return ""  # Return empty string on total failure

    def generate(
        self,
        prompt: str,
        model: Optional[str] = None,
        temperature: float = 0.8,
        max_tokens: int = 1024,
        system: Optional[str] = None,
        retries: int = 3,
    ) -> str:
        """
        Single-turn generation via /api/generate (faster for simple prompts).
        """
        model = model or self.default_model
        payload = {
            "model": model,
            "prompt": prompt,
            "system": system or "",
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }

        for attempt in range(retries):
            try:
                r = requests.post(
                    f"{self.base_url}/api/generate",
                    json=payload,
                    timeout=self.timeout,
                )
                r.raise_for_status()
                return r.json()["response"].strip()
            except requests.exceptions.Timeout:
                time.sleep(2 ** attempt)
            except Exception as e:
                print(f"[Ollama] Generate error: {e}")
                time.sleep(2 ** attempt)

        return ""

    def is_available(self, model: str) -> bool:
        """Check if a specific model is pulled."""
        try:
            r = requests.get(f"{self.base_url}/api/tags", timeout=5)
            models = [m["name"] for m in r.json().get("models", [])]
            return any(model in m for m in models)
        except Exception:
            return False

    def list_models(self) -> List[str]:
        try:
            r = requests.get(f"{self.base_url}/api/tags", timeout=5)
            return [m["name"] for m in r.json().get("models", [])]
        except Exception:
            return []
