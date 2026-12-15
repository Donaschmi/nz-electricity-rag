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
    """No model at all: quotes the most query-relevant sentence from each top source.

    Costs nothing and needs no network, so CI and offline demos still exercise
    the full answer path (citations, source list, abstention).
    """

    name = "extractive"

    def complete(self, system: str, user: str) -> str:
        question = user.split("QUESTION:", 1)[-1].strip().lower()
        q_terms = {t for t in re.findall(r"[a-z0-9]+", question) if len(t) > 3}
        parts = []
        for num, body in re.findall(
            r"\[(\d+)\][^\n]*\n(.*?)(?=\n\[\d+\]|\nQUESTION:|\Z)", user, re.S
        ):
            sentences = re.split(r"(?<=[.!?])\s+", body.strip())
            best = max(
                sentences,
                key=lambda s: len(q_terms & set(re.findall(r"[a-z0-9]+", s.lower()))),
                default="",
            )
            if best:
                parts.append(f"{best.strip()} [{num}]")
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
