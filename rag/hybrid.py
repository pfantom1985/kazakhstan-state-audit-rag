"""BM25 по текстам коллекции и RRF с векторным рангом. Отдельной базы нет."""

import math
import re

_TOKEN_RE = re.compile(r"[a-zа-яёқңғәөүұһі0-9]+", re.IGNORECASE)

RRF_K = 60
BM25_K1 = 1.5
BM25_B = 0.75


def hybrid_enabled(raw: str) -> bool:
    """Включён только при RAG_HYBRID=1."""
    return raw.strip() == "1"


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def bm25_scores(query: str, documents: list[str]) -> list[float]:
    """Okapi BM25. Пустой запрос и документы без токенов дают нули."""
    docs_tokens = [tokenize(document) for document in documents]
    query_tokens = list(dict.fromkeys(tokenize(query)))
    n_docs = len(docs_tokens)
    if n_docs == 0 or not query_tokens:
        return [0.0] * n_docs

    lengths = [len(tokens) for tokens in docs_tokens]
    avgdl = sum(lengths) / n_docs
    if avgdl == 0:
        return [0.0] * n_docs

    df: dict[str, int] = {}
    term_freqs: list[dict[str, int]] = []
    for tokens in docs_tokens:
        counts: dict[str, int] = {}
        for token in tokens:
            counts[token] = counts.get(token, 0) + 1
        term_freqs.append(counts)
        for token in counts:
            df[token] = df.get(token, 0) + 1

    scores = [0.0] * n_docs
    for token in query_tokens:
        doc_freq = df.get(token)
        if not doc_freq:
            continue
        idf = math.log(1.0 + (n_docs - doc_freq + 0.5) / (doc_freq + 0.5))
        for index, counts in enumerate(term_freqs):
            tf = counts.get(token, 0)
            if tf == 0:
                continue
            norm = 1.0 - BM25_B + BM25_B * lengths[index] / avgdl
            denom = tf + BM25_K1 * norm
            scores[index] += idf * (tf * (BM25_K1 + 1.0)) / denom
    return scores


def rrf_fuse(rankings: list[list[str]], *, k: int = RRF_K) -> list[str]:
    """Reciprocal Rank Fusion. Ранг с 1. При равенстве раньше встреченный ключ."""
    scores: dict[str, float] = {}
    seen_at: dict[str, int] = {}
    cursor = 0
    for ranking in rankings:
        for rank, key in enumerate(ranking, start=1):
            if key not in scores:
                seen_at[key] = cursor
                cursor += 1
                scores[key] = 0.0
            scores[key] += 1.0 / (k + rank)
    return sorted(scores, key=lambda key: (-scores[key], seen_at[key]))
