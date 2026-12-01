import json
import os
from typing import List, Dict

import chromadb
from chromadb.config import Settings
from pypdf import PdfReader

from rag.embeddings import load_embedding_model, embed_passages
from rag.chunking import chunk_text, join_page_texts, page_range_for_offsets

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS_DIR = os.path.join(BASE_DIR, "data", "corpus")

CHROMA_PATH = os.getenv("CHROMA_PATH", "chroma_db")
FIXED_COLLECTION_NAME = "kazakhstan_state_audit_fixed"
STRUCT_COLLECTION_NAME = os.getenv(
    "CHROMA_COLLECTION",
    "kazakhstan_state_audit_structure_aware",
)


def load_corpus_metadata() -> List[Dict[str, str]]:
    entries: List[Dict[str, str]] = []
    for name in sorted(os.listdir(CORPUS_DIR)):
        if not name.endswith(".meta.json"):
            continue
        meta_path = os.path.join(CORPUS_DIR, name)
        with open(meta_path, "r", encoding="utf-8") as fh:
            meta = json.load(fh)
        entries.append(meta)
    return entries


def extract_pdf_text_by_page(pdf_path: str) -> Dict[int, str]:
    reader = PdfReader(pdf_path)
    pages_text: Dict[int, str] = {}
    for idx, page in enumerate(reader.pages, start=1):
        try:
            pages_text[idx] = page.extract_text() or ""
        except Exception:
            pages_text[idx] = ""
    return pages_text


def corpus_by_document_id() -> Dict[str, Dict[str, str]]:
    indexed: Dict[str, Dict[str, str]] = {}
    for meta in load_corpus_metadata():
        document_id = str(meta.get("doc_id") or meta.get("document_id") or "")
        if document_id:
            indexed[document_id] = meta
    return indexed


def enrich_stored_metadata(
    meta: Dict,
    chunk_id: str,
    corpus_by_id: Dict[str, Dict],
) -> Dict[str, str | int | float | bool]:
    """Добавляет поля задания в уже записанный чанк. Текст и вектор не трогает."""
    updated: Dict[str, str | int | float | bool] = dict(meta)
    document_id = str(updated.get("doc_id") or updated.get("document_id") or "")
    info = corpus_by_id.get(document_id) or {}
    if document_id and not updated.get("doc_id"):
        updated["doc_id"] = document_id
    if chunk_id and not updated.get("chunk_id"):
        updated["chunk_id"] = chunk_id
    if not updated.get("source_url"):
        updated["source_url"] = str(info.get("source_url") or "")
    if not updated.get("doc_title"):
        updated["doc_title"] = str(
            info.get("title") or updated.get("source") or document_id
        )
    if not str(updated.get("article") or ""):
        numbers = [
            part.strip()
            for part in str(updated.get("articles") or "").split(",")
            if part.strip()
        ]
        if numbers:
            updated["article"] = numbers[0]
    return updated


def backfill_collection_metadata(strategy: str = "structure_aware") -> int:
    """Дописывает metadata выбранной коллекции без пересчёта эмбеддингов."""
    if strategy not in {"fixed_size", "structure_aware"}:
        raise ValueError(
            "strategy должна быть fixed_size или structure_aware"
        )
    client = chromadb.PersistentClient(
        path=CHROMA_PATH,
        settings=Settings(anonymized_telemetry=False),
    )
    collection_name = (
        FIXED_COLLECTION_NAME
        if strategy == "fixed_size"
        else STRUCT_COLLECTION_NAME
    )
    collection = client.get_collection(name=collection_name)
    payload = collection.get(include=["metadatas"])
    ids = list(payload.get("ids") or [])
    metadatas = list(payload.get("metadatas") or [])
    corpus = corpus_by_document_id()
    updated_ids: List[str] = []
    updated_metas: List[Dict[str, str | int | float | bool]] = []
    for chunk_id, meta in zip(ids, metadatas):
        current = dict(meta or {})
        enriched = enrich_stored_metadata(current, chunk_id, corpus)
        if enriched != current:
            updated_ids.append(chunk_id)
            updated_metas.append(enriched)
    batch = 100
    for start in range(0, len(updated_ids), batch):
        collection.update(
            ids=updated_ids[start:start + batch],
            metadatas=updated_metas[start:start + batch],
        )
    return len(updated_ids)


def build_chunk_metadata(
    *,
    document_id: str,
    doc_title: str,
    source_url: str,
    file_name: str,
    chunk_id: str,
    strategy: str,
    idx: int,
    chunk_metadata: Dict,
    start_page: int,
    end_page: int,
) -> Dict[str, str | int]:
    """Метаданные чанка для Chroma. Поля задания лежат рядом со старыми ключами."""
    return {
        "document_id": document_id,
        "doc_id": document_id,
        "source": doc_title,
        "doc_title": doc_title,
        "source_url": source_url,
        "file_name": file_name,
        "chunk_id": chunk_id,
        "chunking_strategy": str(
            chunk_metadata.get("chunking_strategy", strategy)
        ),
        "chunk_index": int(chunk_metadata.get("chunk_index", idx)),
        "section_type": str(chunk_metadata.get("section_type", "")),
        "section_title": str(chunk_metadata.get("section_title", "")),
        "part": str(chunk_metadata.get("part", "")),
        "chapter": str(chunk_metadata.get("chapter", "")),
        "article": str(chunk_metadata.get("article", "")),
        "articles": str(chunk_metadata.get("articles", "")),
        "estimated_tokens": int(chunk_metadata.get("estimated_tokens", 0)),
        "start_page": start_page or 0,
        "end_page": end_page or 0,
    }


def _collection_count(client, collection_name: str) -> int:
    try:
        return int(client.get_collection(name=collection_name).count())
    except Exception:
        return 0


def build_index(
    strategy: str = "structure_aware",
    *,
    if_missing: bool = False,
) -> None:
    if strategy not in {"fixed_size", "structure_aware"}:
        raise ValueError(
            "strategy должна быть fixed_size или structure_aware"
        )

    client = chromadb.PersistentClient(
        path=CHROMA_PATH,
        settings=Settings(anonymized_telemetry=False),
    )

    collection_name = (
        FIXED_COLLECTION_NAME
        if strategy == "fixed_size"
        else STRUCT_COLLECTION_NAME
    )

    existing = _collection_count(client, collection_name)
    if if_missing and existing > 0:
        print(
            f"Индекс уже есть: стратегия={strategy}, "
            f"collection={collection_name}, count={existing}. Пропуск."
        )
        return

    model = load_embedding_model()

    try:
        client.delete_collection(name=collection_name)
    except Exception:
        pass

    collection = client.get_or_create_collection(name=collection_name)

    corpus_entries = load_corpus_metadata()
    print(f"Найдено {len(corpus_entries)} документов в corpus.")

    all_ids: List[str] = []
    all_texts: List[str] = []
    all_metadatas: List[Dict[str, str | int]] = []

    for meta in corpus_entries:
        document_id = meta.get("doc_id") or meta["document_id"]
        doc_title = meta.get("title") or document_id
        source_url = str(meta.get("source_url") or "")
        pdf_path = os.path.join(CORPUS_DIR, meta["file_name"])

        print(f"Индексируем {document_id} из {pdf_path} ...")

        pages_text = extract_pdf_text_by_page(pdf_path)
        full_text, page_spans = join_page_texts(pages_text)

        chunks = chunk_text(
            full_text,
            source=doc_title,
            strategy=strategy,
        )

        print(f"  Получено {len(chunks)} чанков.")

        for idx, chunk in enumerate(chunks):
            chunk_id = f"{document_id}_{strategy}_{idx}"
            chunk_metadata = chunk.metadata
            char_start = chunk_metadata.get("char_start", -1)
            char_end = chunk_metadata.get("char_end", -1)
            start_page, end_page = page_range_for_offsets(
                page_spans,
                int(char_start) if char_start is not None else None,
                int(char_end) if char_end is not None else None,
            )

            all_ids.append(chunk_id)
            all_texts.append(chunk.page_content)
            all_metadatas.append(
                build_chunk_metadata(
                    document_id=document_id,
                    doc_title=doc_title,
                    source_url=source_url,
                    file_name=meta["file_name"],
                    chunk_id=chunk_id,
                    strategy=strategy,
                    idx=idx,
                    chunk_metadata=chunk_metadata,
                    start_page=start_page or 0,
                    end_page=end_page or 0,
                )
            )

    if not all_texts:
        raise RuntimeError("Не найдено чанков для индексации.")

    print(f"Вычисляем эмбеддинги для {len(all_texts)} чанков ...")
    embeddings = embed_passages(model, all_texts)

    print("Сохраняем индекс в Chroma ...")
    collection.add(
        ids=all_ids,
        documents=all_texts,
        metadatas=all_metadatas,
        embeddings=embeddings,
    )

    print(
        f"Индекс построен: стратегия={strategy}, "
        f"collection={collection.name}, count={collection.count()}."
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Build a persistent Chroma index for the corpus.",
    )
    parser.add_argument(
        "--strategy",
        choices=("structure_aware", "fixed_size"),
        default="structure_aware",
        help="Chunking strategy to index.",
    )
    parser.add_argument(
        "--if-missing",
        action="store_true",
        help="Skip when the collection already has chunks.",
    )
    args = parser.parse_args()
    build_index(strategy=args.strategy, if_missing=args.if_missing)
