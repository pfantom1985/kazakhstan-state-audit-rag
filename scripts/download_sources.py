import hashlib
import json
import os
from datetime import datetime, timezone
from typing import List, Dict

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS_DIR = os.path.join(BASE_DIR, "data", "corpus")

ADILET_SOURCES: List[Dict[str, str]] = [
    {
        "document_id": "D1",
        "source_url": "https://adilet.zan.kz/rus/docs/Z1500000392",
        "title": "On State Audit and Financial Control",
        "language": "ru",
        "version_date": "2026-08-11",
    },
    {
        "document_id": "D2",
        "source_url": "https://adilet.zan.kz/rus/docs/V2000021070",
        "title": "Rules for Conducting External State Audit and Financial Control",
        "language": "ru",
        "version_date": "2026-08-11",
    },
    {
        "document_id": "D3",
        "source_url": "https://adilet.zan.kz/rus/docs/V1500012459",
        "title": "Rules for Establishing and Maintaining the Unified State Audit Database",
        "language": "ru",
        "version_date": "2026-08-11",
    },
    {
        "document_id": "D4",
        "source_url": "https://adilet.zan.kz/rus/docs/V1600013647",
        "title": "Procedural Standards for External State Audit",
        "language": "ru",
        "version_date": "2026-08-11",
    },
    {
        "document_id": "D5",
        "source_url": "https://adilet.zan.kz/rus/docs/V2400035504",
        "title": "On Amending Regulatory Resolution No. 12-НҚ of the Supreme Audit Chamber dated 9 September 2024",
        "language": "ru",
        "version_date": "2026-08-11",
    },
]


def ensure_corpus_dir() -> None:
    os.makedirs(CORPUS_DIR, exist_ok=True)


def sha256_file(path: str) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def write_metadata_for_document(source: Dict[str, str]) -> None:
    document_id = source["document_id"]
    pdf_filename = f"{document_id}.pdf"
    pdf_path = os.path.join(CORPUS_DIR, pdf_filename)

    if not os.path.exists(pdf_path):
        raise FileNotFoundError(
            f"Ожидаемый файл {pdf_path} не найден. "
            f"Сначала сохраните PDF вручную и назовите его {pdf_filename}."
        )

    file_size = os.path.getsize(pdf_path)
    sha256 = sha256_file(pdf_path)
    version_date = source.get("version_date") or datetime.now(
        timezone.utc
    ).date().isoformat()

    meta_path = os.path.join(CORPUS_DIR, f"{document_id}.meta.json")
    meta: Dict[str, object] = {}
    if os.path.isfile(meta_path):
        with open(meta_path, "r", encoding="utf-8") as fh:
            loaded = json.load(fh)
        if isinstance(loaded, dict):
            meta.update(loaded)

    meta.update(
        {
            "document_id": document_id,
            "id": document_id,
            "source_url": source["source_url"],
            "pdf_url": None,
            "title": source["title"],
            "language": source.get("language", "ru"),
            "file_name": pdf_filename,
            "file_size_bytes": file_size,
            "sha256": sha256,
            "version_date": version_date,
            "metadata_created_at": datetime.now(
                timezone.utc
            ).isoformat(timespec="seconds"),
        }
    )
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)

    print(
        f"Metadata для {document_id}: {pdf_filename} "
        f"({file_size} bytes, sha256={sha256[:12]}...) → "
        f"{os.path.basename(meta_path)}"
    )


def main() -> None:
    ensure_corpus_dir()

    for source in ADILET_SOURCES:
        try:
            write_metadata_for_document(source)
        except Exception as error:
            print(
                f"[ERROR] {source['document_id']}: "
                f"{type(error).__name__}: {error}"
            )


if __name__ == "__main__":
    main()