"""Чанки укладываются в окно E5. PDF и OpenAI не нужны."""

from itertools import pairwise

from rag.chunking import (
    MAX_PASSAGE_TOKENS,
    OVERLAP_TOKENS,
    count_passage_tokens,
    estimate_tokens,
    fixed_size_chunks,
    join_page_texts,
    load_passage_tokenizer,
    page_range_for_offsets,
    structure_aware_chunks,
)
from rag.embeddings import PASSAGE_PREFIX

_SENTENCE = "Норма государственного аудита и финансовой отчетности. "


def _long_body() -> str:
    return _SENTENCE * 80


def _passage_length(text: str) -> int:
    tokenizer = load_passage_tokenizer()
    return len(tokenizer.encode(PASSAGE_PREFIX + text, add_special_tokens=True))


def test_estimate_tokens_uses_embedding_tokenizer() -> None:
    text = _SENTENCE * 40
    tokenizer = load_passage_tokenizer()
    actual = len(tokenizer.encode(text, add_special_tokens=False))
    assert estimate_tokens(text) == actual
    assert actual != max(1, (len(text) + 3) // 4)
    assert MAX_PASSAGE_TOKENS <= 400
    assert OVERLAP_TOKENS == 50


def test_chunks_stay_within_tokenizer_ceiling() -> None:
    body = _long_body()
    text = f"Статья 3. Пределы\n\n{body}"
    strategies = (
        structure_aware_chunks(text, source="закон"),
        fixed_size_chunks(body, source="закон"),
    )

    for chunks in strategies:
        assert len(chunks) >= 2
        for chunk in chunks:
            assert count_passage_tokens(chunk.page_content) <= MAX_PASSAGE_TOKENS
            assert _passage_length(chunk.page_content) <= 512


def test_long_chunks_overlap() -> None:
    body = _long_body()
    text = f"Статья 4. Перекрытие\n\n{body}"
    groups = (
        structure_aware_chunks(text, source="закон"),
        fixed_size_chunks(body, source="закон"),
    )

    for chunks in groups:
        assert len(chunks) >= 2
        for prev, nxt in pairwise(chunks):
            prev_end = prev.metadata["char_end"]
            next_start = nxt.metadata["char_start"]
            assert next_start < prev_end
            overlap = text[next_start:prev_end]
            if prev.metadata["chunking_strategy"] == "fixed_size":
                overlap = body[next_start:prev_end]
            tokens = count_passage_tokens(overlap)
            assert 20 <= tokens <= 90


def test_article_title_repeats_without_pulling_middle_page() -> None:
    title = "Статья 9. Возмещение ущерба"
    line = "Положение о проверке объектов государственного аудита. "
    pages = {
        1: f"{title}\n\nНачало статьи на первой странице.",
        2: line * 70,
        3: line * 70,
        4: f"УНИКАЛЬНЫЙ_МАРКЕР середины. {line * 70}",
    }
    text, spans = join_page_texts(pages)
    chunks = structure_aware_chunks(text, source="закон")

    assert len(chunks) >= 3
    for chunk in chunks:
        assert title in chunk.page_content

    marked = []
    for chunk in chunks:
        start = chunk.metadata["char_start"]
        end = chunk.metadata["char_end"]
        source_slice = text[start:end]
        if "УНИКАЛЬНЫЙ_МАРКЕР" not in source_slice:
            continue
        marked.append(chunk)
        assert title not in source_slice
        page_start, page_end = page_range_for_offsets(spans, start, end)
        assert page_start is not None
        assert page_end is not None
        assert page_start > 1
        assert page_end >= 4
        assert source_slice in chunk.page_content

    assert marked
