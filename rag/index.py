import json
import os
from typing import List, Dict

import chromadb
from chromadb.config import Settings
from pypdf import PdfReader

from rag.embeddings import load_embedding_model, embed_passages
from rag.chunking import chunk_text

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


def build_index(strategy: str = "structure_aware") -> None:
    if strategy not in {"fixed_size", "structure_aware"}:
        raise ValueError(
            "strategy должна быть fixed_size или structure_aware"
        )

    model = load_embedding_model()

    client = chromadb.PersistentClient(
        path=CHROMA_PATH,
        settings=Settings(anonymized_telemetry=False),
    )

    collection_name = (
        FIXED_COLLECTION_NAME
        if strategy == "fixed_size"
        else STRUCT_COLLECTION_NAME
    )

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
        document_id = meta["document_id"]
        source = meta["title"] or document_id
        pdf_path = os.path.join(CORPUS_DIR, meta["file_name"])

        print(f"Индексируем {document_id} из {pdf_path} ...")

        pages_text = extract_pdf_text_by_page(pdf_path)
        full_text = "\n\n".join(
            text for text in pages_text.values() if text.strip()
        )

        chunks = chunk_text(
            full_text,
            source=source,
            strategy=strategy,
        )

        print(f"  Получено {len(chunks)} чанков.")

        for idx, chunk in enumerate(chunks):
            chunk_id = f"{document_id}_{strategy}_{idx}"
            chunk_metadata = chunk.metadata

            all_ids.append(chunk_id)
            all_texts.append(chunk.page_content)
            all_metadatas.append(
                {
                    "document_id": document_id,
                    "source": source,
                    "file_name": meta["file_name"],
                    "chunking_strategy": str(
                        chunk_metadata.get("chunking_strategy", strategy)
                    ),
                    "chunk_index": int(chunk_metadata.get("chunk_index", idx)),
                    "section_type": str(
                        chunk_metadata.get("section_type", "")
                    ),
                    "section_title": str(
                        chunk_metadata.get("section_title", "")
                    ),
                    "part": str(chunk_metadata.get("part", "")),
                    "chapter": str(chunk_metadata.get("chapter", "")),
                    "article": str(chunk_metadata.get("article", "")),
                    "articles": str(chunk_metadata.get("articles", "")),
                    "estimated_tokens": int(
                        chunk_metadata.get("estimated_tokens", 0)
                    ),
                }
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
    args = parser.parse_args()
    build_index(strategy=args.strategy)
