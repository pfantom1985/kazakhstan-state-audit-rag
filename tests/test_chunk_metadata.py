"""Поля чанка из задания: doc_id, doc_title, source_url, article, chunk_id."""

from rag.agent import _build_sources_payload, _chunk_from_hit
from rag.chunking import (
    article_fields_for_window,
    article_numbers_in_text,
    fixed_size_chunks,
)
from rag.index import build_chunk_metadata, enrich_stored_metadata


def test_index_metadata_stores_required_fields() -> None:
    metadata = build_chunk_metadata(
        document_id="D1",
        doc_title="On State Audit and Financial Control",
        source_url="https://adilet.zan.kz/rus/docs/Z1500000392",
        file_name="D1.pdf",
        chunk_id="D1_structure_aware_0",
        strategy="structure_aware",
        idx=0,
        chunk_metadata={"article": "3", "chunk_index": 0},
        start_page=3,
        end_page=4,
    )

    assert metadata["doc_id"] == "D1"
    assert metadata["doc_title"] == "On State Audit and Financial Control"
    assert metadata["source_url"] == "https://adilet.zan.kz/rus/docs/Z1500000392"
    assert metadata["article"] == "3"
    assert metadata["chunk_id"] == "D1_structure_aware_0"
    assert metadata["document_id"] == "D1"


def test_old_index_hit_fills_source_url_from_corpus_meta() -> None:
    chunk = _chunk_from_hit(
        "текст статьи",
        {
            "document_id": "D1",
            "source": "О государственном аудите и финансовом контроле",
            "article": "3",
        },
        0.2,
        "D1_structure_aware_4",
    )

    assert chunk["doc_id"] == "D1"
    assert chunk["doc_title"] == "О государственном аудите и финансовом контроле"
    assert chunk["source_url"] == "https://adilet.zan.kz/rus/docs/Z1500000392"
    assert chunk["article"] == "3"
    assert chunk["chunk_id"] == "D1_structure_aware_4"


def test_source_payload_exposes_required_fields() -> None:
    sources = _build_sources_payload(
        [
            {
                "text": "норма",
                "document_id": "D2",
                "source": "Правила",
                "article": "9",
                "chunk_id": "D2_fixed_size_1",
            }
        ],
        [0],
        allowed_source_ids=["S1"],
    )

    source = sources[0]
    assert source["doc_id"] == "D2"
    assert source["doc_title"] == "Правила"
    assert source["source_url"] == "https://adilet.zan.kz/rus/docs/V2000021070"
    assert source["article"] == "9"
    assert source["chunk_id"] == "D2_fixed_size_1"


def test_enrich_stored_metadata_fills_assignment_fields() -> None:
    corpus = {
        "D1": {
            "title": "On State Audit and Financial Control",
            "source_url": "https://adilet.zan.kz/rus/docs/Z1500000392",
        }
    }
    stored = {
        "document_id": "D1",
        "source": "О государственном аудите и финансовом контроле",
        "article": "",
        "articles": "9",
        "chunk_index": 15,
    }

    updated = enrich_stored_metadata(stored, "D1_structure_aware_15", corpus)

    assert updated["doc_id"] == "D1"
    assert updated["chunk_id"] == "D1_structure_aware_15"
    assert updated["doc_title"] == "On State Audit and Financial Control"
    assert updated["source_url"] == "https://adilet.zan.kz/rus/docs/Z1500000392"
    assert updated["article"] == "9"
    assert updated["source"] == stored["source"]
    assert "doc_id" not in stored


def test_article_numbers_come_from_headings_only() -> None:
    text = (
        "В соответствии с статьи 5 Закона органы проводят контроль.\n"
        "Статья 3-1. Задачи\n"
        "Текст.\n"
        "Статья 4. Показатели"
    )

    assert article_numbers_in_text(text) == ["3-1", "4"]
    assert article_numbers_in_text("отсылка к статьи 5 Закона") == []


def test_fixed_size_chunk_keeps_heading_article() -> None:
    chunks = fixed_size_chunks(
        "Статья 22. Документы, принимаемые по результатам аудита.",
        source="закон",
    )

    assert len(chunks) == 1
    assert chunks[0].metadata["article"] == "22"
    assert chunks[0].metadata["articles"] == "22"


def test_fixed_size_carries_article_past_the_heading() -> None:
    sentence = "Положение о проверке объектов государственного аудита. "
    text = "Статья 9. Возмещение ущерба\n\n" + sentence * 80
    chunks = fixed_size_chunks(text, source="закон")

    assert len(chunks) >= 2
    assert all(chunk.metadata["article"] == "9" for chunk in chunks)
    assert any("Статья 9" not in chunk.page_content for chunk in chunks)


def test_fixed_size_switches_article_at_next_heading() -> None:
    sentence = "Положение о проверке объектов государственного аудита. "
    text = (
        "Статья 3. Аудит\n\n"
        + sentence * 80
        + "\nСтатья 4. Показатели\n\n"
        + sentence * 80
    )
    chunks = fixed_size_chunks(text, source="закон")
    articles = [str(chunk.metadata["article"]) for chunk in chunks]

    assert articles[0] == "3"
    assert articles[-1] == "4"
    boundary = next(
        chunk
        for chunk in chunks
        if chunk.metadata["articles"] == "3,4"
    )
    assert boundary.metadata["article"] == "3"


def test_window_inherits_current_article_without_heading() -> None:
    article, articles, carried = article_fields_for_window(
        "Хвост нормы без нового заголовка.",
        "9",
    )

    assert article == "9"
    assert articles == "9"
    assert carried == "9"


def test_old_fixed_chunk_article_is_read_from_text() -> None:
    chunk = _chunk_from_hit(
        "Статья 3. Государственный аудит\n1. Целью является повышение эффективности.",
        {
            "document_id": "D1",
            "source": "О государственном аудите и финансовом контроле",
            "article": "",
            "articles": "",
        },
        0.2,
        "D1_fixed_size_4",
    )

    assert chunk["article"] == "3"
    assert chunk["articles"] == "3"


def test_stored_article_wins_over_text() -> None:
    chunk = _chunk_from_hit(
        "Статья 4. Показатели",
        {"document_id": "D1", "article": "3", "articles": "3"},
        0.2,
        "D1_structure_aware_6",
    )

    assert chunk["article"] == "3"
    assert chunk["articles"] == "3"
