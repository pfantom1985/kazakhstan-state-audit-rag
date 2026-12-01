"""Номера страниц считаются по смещениям чанка, без PDF и Chroma."""

from rag.agent import _build_sources_payload
from rag.chunking import (
    fixed_size_chunks,
    join_page_texts,
    page_range_for_offsets,
    structure_aware_chunks,
)


def test_join_skips_empty_pages_and_keeps_offsets() -> None:
    text, spans = join_page_texts({1: "ааа", 2: "  ", 3: "ббб"})

    assert text == "ааа\n\nббб"
    assert spans == [(1, 0, 3), (3, 5, 8)]


def test_page_range_covers_intersecting_pages() -> None:
    spans = [(1, 0, 3), (3, 5, 8)]

    assert page_range_for_offsets(spans, 0, 3) == (1, 1)
    assert page_range_for_offsets(spans, 4, 8) == (3, 3)
    assert page_range_for_offsets(spans, 2, 6) == (1, 3)
    assert page_range_for_offsets(spans, None, 3) == (None, None)


def test_fixed_size_chunk_keeps_character_span() -> None:
    text = "альфа бета гамма дельта эпсилон зета эта тета йота каппа"
    chunks = fixed_size_chunks(
        text,
        source="закон",
        max_tokens=2,
        overlap_tokens=0,
    )

    assert len(chunks) >= 2
    cursor = 0
    mask = list(text)
    for chunk in chunks:
        start = chunk.metadata["char_start"]
        end = chunk.metadata["char_end"]
        assert chunk.page_content == text[start:end]
        assert start >= cursor
        cursor = end
        for index in range(start, end):
            mask[index] = " "

    assert text[: chunks[0].metadata["char_start"]].strip() == ""
    assert text[chunks[-1].metadata["char_end"] :].strip() == ""
    assert "".join(mask).strip() == ""


def test_structure_chunk_span_covers_article_body() -> None:
    text, spans = join_page_texts(
        {
            1: "Статья 1. Цель\n\nТекст первой страницы.",
            2: "Текст второй страницы.",
        }
    )
    chunks = structure_aware_chunks(text, source="закон")

    assert chunks
    start = chunks[0].metadata["char_start"]
    end = chunks[0].metadata["char_end"]
    assert page_range_for_offsets(spans, start, end) == (1, 2)


def test_source_payload_exposes_pages_and_section() -> None:
    sources = _build_sources_payload(
        [
            {
                "text": "норма",
                "document_id": "D1",
                "source": "Закон",
                "section_type": "article",
                "section_title": "Статья 1",
                "section": "Статья 1",
                "part": "",
                "chapter": "",
                "article": "1",
                "articles": "1",
                "start_page": 4,
                "end_page": 5,
                "distance": 0.1,
            }
        ],
        [0],
        allowed_source_ids=["S1"],
    )

    assert sources[0]["section_title"] == "Статья 1"
    assert sources[0]["section"] == "Статья 1"
    assert sources[0]["start_page"] == 4
    assert sources[0]["end_page"] == 5
