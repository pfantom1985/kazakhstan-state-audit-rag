from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langfuse import Langfuse

from logging_config import logger

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
PROMPTS_DIR = BASE_DIR / "prompts"
PROMPT_LABEL = "production"


def _read_snapshot(name: str) -> str:
    path = PROMPTS_DIR / f"{name}.md"
    if not path.is_file():
        raise FileNotFoundError(f"Local prompt snapshot not found: {path}")
    return path.read_text(encoding="utf-8").strip()


def _init_langfuse() -> Langfuse | None:
    public_key = os.getenv("LANGFUSE_PUBLIC_KEY")
    secret_key = os.getenv("LANGFUSE_SECRET_KEY")
    base_url = os.getenv("LANGFUSE_BASE_URL", "https://cloud.langfuse.com")

    if not public_key or not secret_key:
        return None

    try:
        return Langfuse(
            public_key=public_key,
            secret_key=secret_key,
            base_url=base_url,
        )
    except Exception:
        logger.exception("Не удалось инициализировать Langfuse Prompt loader.")
        return None


def _prompt_to_text(prompt: Any) -> str:
    compiled = prompt.compile()

    if isinstance(compiled, str):
        return compiled.strip()

    if isinstance(compiled, list):
        parts = []
        for message in compiled:
            role = message.get("role", "system")
            content = message.get("content", "")
            parts.append(f"{role}: {content}")
        return "\n".join(parts).strip()

    raise TypeError(f"Unsupported Langfuse prompt format: {type(compiled)!r}")


def load_prompt(
    name: str,
    label: str = PROMPT_LABEL,
) -> tuple[str, str]:
    """
    Загружает prompt из Langfuse по name/label.
    Локальный prompts/<name>.md — обязательный fallback и Git snapshot.
    Возвращает (prompt_text, prompt_version).
    """
    snapshot = _read_snapshot(name)
    langfuse = _init_langfuse()

    if langfuse is None:
        logger.warning(
            "Langfuse Prompt %s/%s недоступен; используется local snapshot.",
            name,
            label,
        )
        return snapshot, f"{name}.md@local"

    try:
        prompt = langfuse.get_prompt(
            name,
            label=label,
            type="text",
            fallback=snapshot,
        )
        text = _prompt_to_text(prompt)
        version = getattr(prompt, "version", None)
        version_label = getattr(prompt, "labels", None)

        if version is not None:
            return text, f"{name}@v{version}"
        if version_label:
            return text, f"{name}@{label}"
        return text, f"{name}@{label}"
    except Exception:
        logger.exception(
            "Не удалось получить Langfuse Prompt %s/%s; используется snapshot.",
            name,
            label,
        )
        return snapshot, f"{name}.md@local"


def load_system_prompt() -> tuple[str, str]:
    return load_prompt("system", label=PROMPT_LABEL)


def load_judge_prompt() -> tuple[str, str]:
    return load_prompt("judge", label=PROMPT_LABEL)
