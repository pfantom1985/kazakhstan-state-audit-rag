"""Корпус — русские PDF. Английские копии Adilet их не заменяют."""

import hashlib
import json
from pathlib import Path

CORPUS = Path(__file__).resolve().parents[1] / "data" / "corpus"

ASSIGNED = {
    "D1": {
        "title": "On State Audit and Financial Control",
        "source_url": "https://adilet.zan.kz/rus/docs/Z1500000392",
        "english_available": True,
    },
    "D2": {
        "title": "Rules for Conducting External State Audit and Financial Control",
        "source_url": "https://adilet.zan.kz/rus/docs/V2000021070",
        "english_available": False,
    },
    "D3": {
        "title": "Rules for Establishing and Maintaining the Unified State Audit Database",
        "source_url": "https://adilet.zan.kz/rus/docs/V1500012459",
        "english_available": False,
    },
    "D4": {
        "title": "Procedural Standards for External State Audit",
        "source_url": "https://adilet.zan.kz/rus/docs/V1600013647",
        "english_available": False,
    },
    "D5": {
        "title": "On Amending Regulatory Resolution No. 12-НҚ of the Supreme Audit Chamber dated 9 September 2024",
        "source_url": "https://adilet.zan.kz/rus/docs/V2400035504",
        "english_available": False,
    },
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def test_cohort_pdfs_stay_russian() -> None:
    manifest = json.loads((CORPUS / "manifest.json").read_text(encoding="utf-8"))
    documents = manifest["documents"]

    assert [item["id"] for item in documents] == list(ASSIGNED)
    assert "do not replace the cohort PDFs" in manifest["cohort_rule"]

    for item in documents:
        assigned = ASSIGNED[item["id"]]
        meta_path = CORPUS / f"{item['id']}.meta.json"
        pdf_path = CORPUS / f"{item['id']}.pdf"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

        assert pdf_path.is_file()
        assert item["language"] == meta["language"] == "ru"
        assert item["title"] == meta["title"] == assigned["title"]
        assert item["source_url"] == meta["source_url"] == assigned["source_url"]
        assert item["english_available"] is meta["english_available"] is assigned["english_available"]
        assert item["sha256"] == meta["sha256"] == _sha256(pdf_path)
        assert meta["version_date"]
        assert meta["id"] == item["id"]
        assert "cohort PDF" in meta["replacement_record"] or "Russian" in meta["replacement_record"]
        assert meta["english_check"]
