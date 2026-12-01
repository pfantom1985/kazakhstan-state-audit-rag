"""p1-support не приходил. Контракт держат локальные модули."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_submission_is_one_github_repository() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    url = "https://github.com/pfantom1985/kazakhstan-state-audit-rag"
    assert readme.count(url) == 1


def test_instructor_support_package_is_absent() -> None:
    assert not (ROOT / "p1-support").exists()


def test_local_modules_cover_the_support_package() -> None:
    embeddings = (ROOT / "rag" / "embeddings.py").read_text(encoding="utf-8")
    metrics = (ROOT / "eval" / "metrics.py").read_text(encoding="utf-8")
    judge = (ROOT / "rag" / "langfuse.py").read_text(encoding="utf-8")
    runner = (ROOT / "eval" / "run.py").read_text(encoding="utf-8")

    assert 'QUERY_PREFIX = "query: "' in embeddings
    assert 'PASSAGE_PREFIX = "passage: "' in embeddings
    assert "normalize_embeddings=True" in embeddings
    assert "EMBEDDING_REVISION = " in embeddings
    assert "def document_recall_at_k" in metrics
    assert "def citation_correctness" in metrics
    assert "def refusal_fields" in metrics
    assert "def judge_answer" in judge
    assert (ROOT / "prompts" / "judge.md").is_file()
    assert "judge_answer(" in runner

    for relative in ("rag/agent.py", "api/main.py", "ui/app.py"):
        assert "judge_answer" not in (ROOT / relative).read_text(encoding="utf-8")
