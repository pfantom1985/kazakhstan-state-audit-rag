from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from langchain_core.documents import Document

# multilingual-e5-base режет 512 токенов вместе со спецтокенами.
# «passage: » — 2 токена плюс bos/eos, поэтому сам пассаж держим около 400.
MAX_PASSAGE_TOKENS = 400
OVERLAP_TOKENS = 50


@dataclass(frozen=True)
class Section:
    kind: str
    title: str
    body: str
    chapter: str | None
    part: str | None
    article: str | None
    span_start: int | None = None
    span_end: int | None = None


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
ARTICLE_HEADING_RE = re.compile(r"(?im)^Статья\s+(\d+(?:-\d+)?)")
ARTICLE_START_RE = re.compile(r"(?i)\s*Статья\s+\d+(?:-\d+)?")


@lru_cache(maxsize=1)
def load_passage_tokenizer():
    """Токенизатор той же embedding-модели, без загрузки весов."""
    from transformers import AutoTokenizer

    from rag.embeddings import EMBEDDING_MODEL, pinned_revision

    tokenizer = AutoTokenizer.from_pretrained(
        EMBEDDING_MODEL,
        revision=pinned_revision(EMBEDDING_MODEL),
        local_files_only=True,
    )
    # Считаем куски длиннее окна модели. В энкодер такая строка не идёт.
    tokenizer.model_max_length = 10**12
    return tokenizer


def count_passage_tokens(text: str) -> int:
    if not text:
        return 0
    tokenizer = load_passage_tokenizer()
    return len(tokenizer.encode(text, add_special_tokens=False))


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, count_passage_tokens(text))


def _stripped_span(text: str, start: int, end: int) -> tuple[str, int, int]:
    raw = text[start:end]
    leading = len(raw) - len(raw.lstrip())
    stripped = raw.strip()
    span_start = start + leading
    return stripped, span_start, span_start + len(stripped)


def join_page_texts(pages: dict[int, str]) -> tuple[str, list[tuple[int, int, int]]]:
    """Склеивает страницы и запоминает их смещения в уже нормализованном тексте."""
    parts: list[str] = []
    spans: list[tuple[int, int, int]] = []
    cursor = 0

    for page_no in sorted(pages):
        normalized = _normalize(pages[page_no])
        if not normalized:
            continue
        if parts:
            cursor += 2
        start = cursor
        parts.append(normalized)
        cursor += len(normalized)
        spans.append((page_no, start, cursor))

    return "\n\n".join(parts), spans


def page_range_for_offsets(
    spans: list[tuple[int, int, int]],
    start: int | None,
    end: int | None,
) -> tuple[int | None, int | None]:
    if start is None or end is None or end <= start:
        return None, None

    pages = [
        page
        for page, span_start, span_end in spans
        if span_start < end and start < span_end
    ]
    if not pages:
        return None, None
    return pages[0], pages[-1]


def _normalize(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _article_number(title: str) -> str | None:
    match = ARTICLE_NUMBER_RE.search(title)
    return match.group(1) if match else None


def article_numbers_in_text(text: str) -> list[str]:
    """Номера из заголовков «Статья N», не из отсылок внутри абзаца."""
    numbers: list[str] = []
    for match in ARTICLE_HEADING_RE.finditer(text):
        number = match.group(1)
        if number not in numbers:
            numbers.append(number)
    return numbers


def article_fields_for_window(fragment: str, current: str) -> tuple[str, str, str]:
    """Номер на начало окна. Хвост без нового заголовка наследует current."""
    numbers = article_numbers_in_text(fragment)
    starts_with_heading = ARTICLE_START_RE.match(fragment) is not None
    if starts_with_heading and numbers:
        article = numbers[0]
    elif current:
        article = current
    elif numbers:
        article = numbers[0]
    else:
        article = ""

    ordered: list[str] = []
    if article:
        ordered.append(article)
    for number in numbers:
        if number not in ordered:
            ordered.append(number)
    carried = numbers[-1] if numbers else article
    return article, ",".join(ordered), carried


def _context_prefix(
    *,
    part: str | None,
    chapter: str | None,
    article: str | None,
) -> str:
    items = [item for item in (part, chapter, article) if item]
    return "\n".join(items)


def _token_pieces(text: str) -> list[tuple[int, int, int]]:
    """Монотонные куски (char_start, char_end, token_cost) без спецтокенов."""
    tokenizer = load_passage_tokenizer()
    space_id = tokenizer.convert_tokens_to_ids("▁")
    encoded = tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=False,
        verbose=False,
    )
    pieces: list[tuple[int, int, int]] = []
    pending = 0
    for token_id, (start, end) in zip(
        encoded["input_ids"],
        encoded["offset_mapping"],
        strict=True,
    ):
        # Отдельный ▁ иногда указывает на первую букву следующего слова.
        phantom_space = int(token_id) == space_id and bool(text[start:end].strip())
        if end <= start or phantom_space:
            pending += 1
            continue
        if pieces:
            start = max(start, pieces[-1][1])
        if end <= start:
            pending += 1
            continue
        pieces.append((start, end, pending + 1))
        pending = 0
    if pending and pieces:
        start, end, cost = pieces[-1]
        pieces[-1] = (start, end, cost + pending)
    return pieces


def _stripped_bounds(text: str, start: int, end: int) -> tuple[int, int] | None:
    raw = text[start:end]
    stripped = raw.strip()
    if not stripped:
        return None
    leading = len(raw) - len(raw.lstrip())
    bound_start = start + leading
    return bound_start, bound_start + len(stripped)


def _raw_bounds(
    text: str,
    pieces: list[tuple[int, int, int]],
    start_idx: int,
    end: int,
) -> tuple[int, int]:
    raw_start = 0 if start_idx == 0 else pieces[start_idx][0]
    raw_end = len(text) if end >= len(pieces) else pieces[end - 1][1]
    return raw_start, raw_end


def _token_windows(
    text: str,
    *,
    max_tokens: int,
    overlap: int,
    prefix: str = "",
) -> list[tuple[int, int]]:
    """Окна в символах text. prefix + срез укладывается в max_tokens.

    Смещения относятся только к text. prefix в них не входит: повтор
    заголовка статьи не должен сдвигать страницу середины текста.
    """
    if not text:
        return []
    if count_passage_tokens(prefix + text) <= max_tokens:
        bounds = _stripped_bounds(text, 0, len(text))
        return [bounds] if bounds else []

    pieces = _token_pieces(text)
    if not pieces:
        bounds = _stripped_bounds(text, 0, len(text))
        return [bounds] if bounds else []

    prefix_tokens = count_passage_tokens(prefix) if prefix else 0
    body_budget = max(1, max_tokens - prefix_tokens)
    windows: list[tuple[int, int]] = []
    start_idx = 0
    piece_count = len(pieces)

    while start_idx < piece_count:
        cost = 0
        end_idx = start_idx
        while (
            end_idx < piece_count and cost + pieces[end_idx][2] <= body_budget
        ):
            cost += pieces[end_idx][2]
            end_idx += 1
        if end_idx == start_idx:
            end_idx = start_idx + 1

        while end_idx > start_idx + 1:
            raw_start, raw_end = _raw_bounds(text, pieces, start_idx, end_idx)
            bounds = _stripped_bounds(text, raw_start, raw_end)
            piece = text[bounds[0] : bounds[1]] if bounds else ""
            if count_passage_tokens(prefix + piece) <= max_tokens:
                break
            end_idx -= 1

        while end_idx < piece_count:
            raw_start, raw_end = _raw_bounds(
                text,
                pieces,
                start_idx,
                end_idx + 1,
            )
            bounds = _stripped_bounds(text, raw_start, raw_end)
            piece = text[bounds[0] : bounds[1]] if bounds else ""
            if count_passage_tokens(prefix + piece) > max_tokens:
                break
            end_idx += 1

        raw_start, raw_end = _raw_bounds(text, pieces, start_idx, end_idx)
        bounds = _stripped_bounds(text, raw_start, raw_end)
        if bounds and (not windows or windows[-1] != bounds):
            windows.append(bounds)
        if end_idx >= piece_count:
            break

        next_start = end_idx
        overlap_tokens = 0
        while next_start > start_idx + 1 and overlap_tokens < overlap:
            next_start -= 1
            overlap_tokens += pieces[next_start][2]
        if next_start <= start_idx:
            next_start = start_idx + 1
        start_idx = next_start

    return windows


def parse_structure(text: str) -> list[Section]:
    text = _normalize(text)
    matches = list(HEADING_RE.finditer(text))

    if not matches:
        body, span_start, span_end = _stripped_span(text, 0, len(text))
        return [
            Section(
                kind="document",
                title="",
                body=body,
                part=None,
                chapter=None,
                article=None,
                span_start=span_start,
                span_end=span_end,
            )
        ]

    sections: list[Section] = []
    current_part: str | None = None
    current_chapter: str | None = None

    preamble, preamble_start, preamble_end = _stripped_span(
        text,
        0,
        matches[0].start(),
    )
    if preamble:
        sections.append(
            Section(
                kind="preamble",
                title="Преамбула",
                body=preamble,
                part=None,
                chapter=None,
                article=None,
                span_start=preamble_start,
                span_end=preamble_end,
            )
        )

    for index, match in enumerate(matches):
        title = match.group(0).strip()
        raw_body_end = (
            matches[index + 1].start() if index + 1 < len(matches) else len(text)
        )
        body, _body_start, body_end = _stripped_span(
            text,
            match.end(),
            raw_body_end,
        )
        span_start = match.start()
        span_end = body_end if body else match.end()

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
                span_start=span_start,
                span_end=span_end,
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
    char_start: int | None = None,
    char_end: int | None = None,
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
        "char_start": char_start if char_start is not None else -1,
        "char_end": char_end if char_end is not None else -1,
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
    pending_start: int | None = None
    pending_end: int | None = None

    def flush_pending() -> None:
        nonlocal pending_text, pending_section, pending_articles
        nonlocal pending_start, pending_end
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
                char_start=pending_start,
                char_end=pending_end,
            )
        )
        pending_text = ""
        pending_section = None
        pending_articles = []
        pending_start = None
        pending_end = None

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

        if count_passage_tokens(content) > MAX_PASSAGE_TOKENS:
            flush_pending()

            prefix = f"{context}\n\n" if context else ""
            body_start = (section.span_end or 0) - len(body)
            for local_start, local_end in _token_windows(
                body,
                max_tokens=MAX_PASSAGE_TOKENS,
                overlap=OVERLAP_TOKENS,
                prefix=prefix,
            ):
                fragment = body[local_start:local_end]
                if not fragment:
                    continue
                # Первый кусок включает реальный заголовок в исходнике.
                # Дальше заголовок только в тексте чанка, не в смещении.
                fragment_start = body_start + local_start
                if local_start == 0 and section.span_start is not None:
                    fragment_start = section.span_start
                chunks.append(
                    _build_document(
                        f"{prefix}{fragment}".strip(),
                        source=source,
                        strategy=strategy,
                        chunk_index=len(chunks),
                        section=section,
                        article_numbers=[section.article] if section.article else [],
                        char_start=fragment_start,
                        char_end=body_start + local_end,
                    )
                )
            continue

        if not pending_text:
            pending_text = content
            pending_section = section
            pending_articles = [section.article] if section.article else []
            pending_start = section.span_start
            pending_end = section.span_end
            continue

        same_context = (
            pending_section.part == section.part
            and pending_section.chapter == section.chapter
        )
        candidate = f"{pending_text}\n\n{content}"

        if same_context and count_passage_tokens(candidate) <= MAX_PASSAGE_TOKENS:
            pending_text = candidate
            if section.article:
                pending_articles.append(section.article)
            if section.span_end is not None:
                pending_end = section.span_end
            continue

        flush_pending()
        pending_text = content
        pending_section = section
        pending_articles = [section.article] if section.article else []
        pending_start = section.span_start
        pending_end = section.span_end

    flush_pending()
    return chunks

def fixed_size_chunks(
    text: str,
    *,
    source: str,
    max_tokens: int = MAX_PASSAGE_TOKENS,
    overlap_tokens: int = OVERLAP_TOKENS,
    strategy: str = "fixed_size",
) -> list[Document]:
    text = _normalize(text)
    if not text:
        return []

    chunks: list[Document] = []
    current_article = ""
    for start, end in _token_windows(
        text,
        max_tokens=max_tokens,
        overlap=overlap_tokens,
    ):
        fragment = text[start:end]
        if not fragment:
            continue
        article, articles, current_article = article_fields_for_window(
            fragment,
            current_article,
        )
        section = Section(
            kind="fixed_size",
            title="",
            body="",
            part=None,
            chapter=None,
            article=article or None,
            span_start=start,
            span_end=end,
        )
        chunks.append(
            _build_document(
                fragment,
                source=source,
                strategy=strategy,
                chunk_index=len(chunks),
                section=section,
                article_numbers=[
                    number for number in articles.split(",") if number
                ],
                char_start=start,
                char_end=end,
            )
        )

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
