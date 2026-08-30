from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from langchain_core.documents import Document


CHARS_PER_TOKEN = 4
TARGET_TOKENS = 1_000
MIN_TOKENS = 800
MAX_TOKENS = 1_200

TARGET_CHARS = TARGET_TOKENS * CHARS_PER_TOKEN
MIN_CHARS = MIN_TOKENS * CHARS_PER_TOKEN
MAX_CHARS = MAX_TOKENS * CHARS_PER_TOKEN


@dataclass(frozen=True)
class Section:
    kind: str
    title: str
    body: str
    chapter: str | None
    part: str | None
    article: str | None


HEADING_RE = re.compile(
    r"""(?im)^
    (?:
        (?P<part>Раздел\s+(?:[IVXLCDM]+|\d+)\.?\s*.*)
        |
        (?P<chapter>Глава\s+(?:[IVXLCDM]+|\d+)\.?\s*.*)
        |
        (?P<article>Статья\s+\d+(?:-\d+)?\.?\s*.*)
    )
    $""",
    re.VERBOSE,
)

ARTICLE_NUMBER_RE = re.compile(r"(?i)\bСтатья\s+(\d+(?:-\d+)?)")


def estimate_tokens(text: str) -> int:
    return max(1, (len(text) + CHARS_PER_TOKEN - 1) // CHARS_PER_TOKEN)


def _normalize(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _paragraphs(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]


def _article_number(title: str) -> str | None:
    match = ARTICLE_NUMBER_RE.search(title)
    return match.group(1) if match else None


def _context_prefix(
    *,
    part: str | None,
    chapter: str | None,
    article: str | None,
) -> str:
    items = [item for item in (part, chapter, article) if item]
    return "\n".join(items)


def _split_long_text(text: str, max_chars: int) -> list[str]:
    text = text.strip()
    if len(text) <= max_chars:
        return [text]

    pieces: list[str] = []
    current = ""

    for paragraph in _paragraphs(text):
        if not current:
            current = paragraph
            continue

        candidate = f"{current}\n\n{paragraph}"
        if len(candidate) <= max_chars:
            current = candidate
        else:
            pieces.append(current)
            current = paragraph

    if current:
        pieces.append(current)

    result: list[str] = []
    for piece in pieces:
        if len(piece) <= max_chars:
            result.append(piece)
            continue

        sentences = re.split(r"(?<=[.!?;:])\s+", piece)
        current = ""
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            candidate = f"{current} {sentence}".strip()
            if current and len(candidate) > max_chars:
                result.append(current)
                current = sentence
            else:
                current = candidate

        if current:
            result.append(current)

    return result or [text]


def parse_structure(text: str) -> list[Section]:
    text = _normalize(text)
    matches = list(HEADING_RE.finditer(text))

    if not matches:
        return [
            Section(
                kind="document",
                title="",
                body=text,
                part=None,
                chapter=None,
                article=None,
            )
        ]

    sections: list[Section] = []
    current_part: str | None = None
    current_chapter: str | None = None

    preamble = text[: matches[0].start()].strip()
    if preamble:
        sections.append(
            Section(
                kind="preamble",
                title="Преамбула",
                body=preamble,
                part=None,
                chapter=None,
                article=None,
            )
        )

    for index, match in enumerate(matches):
        title = match.group(0).strip()
        body_end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        body = text[match.end() : body_end].strip()

        if match.group("part"):
            current_part = title
            current_chapter = None
            kind = "part"
            article = None
        elif match.group("chapter"):
            current_chapter = title
            kind = "chapter"
            article = None
        else:
            kind = "article"
            article = _article_number(title)

        sections.append(
            Section(
                kind=kind,
                title=title,
                body=body,
                part=current_part,
                chapter=current_chapter,
                article=article,
            )
        )

    return sections


def _build_document(
    text: str,
    *,
    source: str,
    strategy: str,
    chunk_index: int,
    section: Section,
    article_numbers: list[str],
) -> Document:
    metadata: dict[str, Any] = {
        "source": source,
        "chunking_strategy": strategy,
        "chunk_index": chunk_index,
        "section_type": section.kind,
        "section_title": section.title,
        "part": section.part or "",
        "chapter": section.chapter or "",
        "article": section.article or "",
        "articles": ",".join(article_numbers),
        "estimated_tokens": estimate_tokens(text),
    }
    return Document(page_content=text, metadata=metadata)


def structure_aware_chunks(
    text: str,
    *,
    source: str,
    strategy: str = "structure_aware",
) -> list[Document]:
    sections = parse_structure(text)
    chunks: list[Document] = []

    pending_text = ""
    pending_section: Section | None = None
    pending_articles: list[str] = []

    def flush_pending() -> None:
        nonlocal pending_text, pending_section, pending_articles
        if not pending_text or pending_section is None:
            return

        chunks.append(
            _build_document(
                pending_text.strip(),
                source=source,
                strategy=strategy,
                chunk_index=len(chunks),
                section=pending_section,
                article_numbers=pending_articles,
            )
        )
        pending_text = ""
        pending_section = None
        pending_articles = []

    for section in sections:
        if section.kind in {"part", "chapter"} and not section.body:
            continue

        context = _context_prefix(
            part=section.part,
            chapter=section.chapter,
            article=section.title if section.kind == "article" else None,
        )
        body = section.body.strip()

        if not body:
            continue

        content = "\n\n".join(
            item for item in (context, body) if item
        ).strip()

        if len(content) > MAX_CHARS:
            flush_pending()

            prefix = f"{context}\n\n" if context else ""
            body_limit = max(1, MAX_CHARS - len(prefix))

            for fragment in _split_long_text(body, body_limit):
                fragment_with_context = f"{prefix}{fragment}".strip()
                chunks.append(
                    _build_document(
                        fragment_with_context,
                        source=source,
                        strategy=strategy,
                        chunk_index=len(chunks),
                        section=section,
                        article_numbers=[section.article] if section.article else [],
                    )
                )
            continue

        if not pending_text:
            pending_text = content
            pending_section = section
            pending_articles = [section.article] if section.article else []
            continue

        same_context = (
            pending_section.part == section.part
            and pending_section.chapter == section.chapter
        )
        candidate = f"{pending_text}\n\n{content}"

        if same_context and len(candidate) <= MAX_CHARS:
            pending_text = candidate
            if section.article:
                pending_articles.append(section.article)
            continue

        flush_pending()
        pending_text = content
        pending_section = section
        pending_articles = [section.article] if section.article else []

    flush_pending()
    return chunks

def fixed_size_chunks(
    text: str,
    *,
    source: str,
    chunk_size: int = TARGET_CHARS,
    overlap: int = 400,
    strategy: str = "fixed_size",
) -> list[Document]:
    text = _normalize(text)
    if not text:
        return []

    chunks: list[Document] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        fragment = text[start:end].strip()

        if fragment:
            section = Section(
                kind="fixed_size",
                title="",
                body="",
                part=None,
                chapter=None,
                article=None,
            )
            chunks.append(
                _build_document(
                    fragment,
                    source=source,
                    strategy=strategy,
                    chunk_index=len(chunks),
                    section=section,
                    article_numbers=[],
                )
            )

        if end == len(text):
            break
        start = max(end - overlap, start + 1)

    return chunks


def chunk_text(
    text: str,
    *,
    source: str,
    strategy: str = "structure_aware",
) -> list[Document]:
    if strategy == "structure_aware":
        return structure_aware_chunks(text, source=source, strategy=strategy)
    if strategy == "fixed_size":
        return fixed_size_chunks(text, source=source, strategy=strategy)
    raise ValueError(
        "Unsupported strategy. Use 'structure_aware' or 'fixed_size'."
    )
