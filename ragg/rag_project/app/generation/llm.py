from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator

import httpx


class LLMProvider(ABC):
    @abstractmethod
    def generate(self, prompt: str) -> str: ...

    def stream(self, prompt: str) -> Iterator[str]:
        yield self.generate(prompt)


class GroqProvider(LLMProvider):
    def __init__(self, api_key: str | None, model: str):
        if not api_key:
            raise RuntimeError("GROQ_API_KEY is required when LLM_PROVIDER=groq")
        try:
            from groq import Groq
        except ImportError as exc:
            raise RuntimeError("Install the groq package to use Groq") from exc
        self.client, self.model = Groq(api_key=api_key), model

    def generate(self, prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model, messages=[{"role": "user", "content": prompt}], temperature=0
        )
        return (response.choices[0].message.content or "").strip()

    def stream(self, prompt: str) -> Iterator[str]:
        response = self.client.chat.completions.create(
            model=self.model, messages=[{"role": "user", "content": prompt}], temperature=0, stream=True
        )
        for event in response:
            text = event.choices[0].delta.content
            if text: yield text


class OllamaProvider(LLMProvider):
    def __init__(self, url: str, model: str):
        self.url, self.model = url.rstrip("/"), model

    def generate(self, prompt: str) -> str:
        response = httpx.post(f"{self.url}/api/generate", json={"model": self.model, "prompt": prompt, "stream": False}, timeout=120)
        response.raise_for_status()
        return response.json()["response"].strip()


def create_llm(provider: str, model: str, api_key: str | None = None, ollama_url: str = "http://localhost:11434") -> LLMProvider:
    if provider.lower() == "groq": return GroqProvider(api_key, model)
    if provider.lower() == "ollama": return OllamaProvider(ollama_url, model)
    raise ValueError("LLM provider must be 'groq' or 'ollama'")
