"""Answer generators behind one interface: Azure OpenAI, or an extractive no-LLM fallback."""

from __future__ import annotations

import re
from typing import Protocol

from emrag.config import Settings

NO_ANSWER = "INSUFFICIENT_CONTEXT"


class LLM(Protocol):
    name: str

    def complete(self, system: str, user: str) -> str: ...


class AzureOpenAILLM:
    def __init__(self, endpoint: str, api_key: str, deployment: str, api_version: str):
        from openai import AzureOpenAI

        self.name = f"azure-openai:{deployment}"
        self.deployment = deployment
        self.client = AzureOpenAI(azure_endpoint=endpoint, api_key=api_key, api_version=api_version)

    def complete(self, system: str, user: str) -> str:
        resp = self.client.chat.completions.create(
            model=self.deployment,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0,
            max_tokens=500,
        )
        return resp.choices[0].message.content or ""


class ExtractiveLLM:
    """No model at all: quotes the most query-relevant sentence from the top sources.

    Costs nothing and needs no network, so CI and offline demos still exercise
    the full answer path (citations, source list, abstention). A sentence is only
    quoted if it shares at least half of the question's content words; otherwise
    it reports INSUFFICIENT_CONTEXT, like the LLM is instructed to.
    """

    name = "extractive"
    max_sentence_words = 60

    @staticmethod
    def _terms(text: str) -> set[str]:
        return {t.rstrip("s") for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) > 3}

    def complete(self, system: str, user: str) -> str:
        q_terms = self._terms(user.split("QUESTION:", 1)[-1])
        needed = max(1, (len(q_terms) + 1) // 2)
        block = re.compile(r"\[(\d+)\][^\n]*\n(.*?)(?=\n\[\d+\]|\nQUESTION:|\Z)", re.S)
        parts = []
        for num, body in block.findall(user):
            sentences = [
                s.strip()
                for s in re.split(r"(?<=[.!?])\s+|\n+", body)
                if s.strip() and len(s.split()) <= self.max_sentence_words
            ]
            scored = [(len(q_terms & self._terms(s)), s) for s in sentences]
            overlap, best = max(scored, default=(0, ""))
            if overlap >= needed:
                parts.append(f"{best} [{num}]")
            if len(parts) == 2:
                break
        return " ".join(parts) if parts else NO_ANSWER


def get_llm(settings: Settings) -> LLM:
    if settings.emrag_llm == "azure_openai":
        missing = [
            n
            for n in ("azure_openai_endpoint", "azure_openai_api_key", "azure_openai_deployment")
            if not getattr(settings, n)
        ]
        if missing:
            raise SystemExit(
                f"EMRAG_LLM=azure_openai needs: {', '.join(m.upper() for m in missing)}"
            )
        return AzureOpenAILLM(
            settings.azure_openai_endpoint,
            settings.azure_openai_api_key,
            settings.azure_openai_deployment,
            settings.azure_openai_api_version,
        )
    return ExtractiveLLM()
