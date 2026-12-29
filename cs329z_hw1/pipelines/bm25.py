"""BM25 retriever built on an in-memory inverted index."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import math

from cs329z_hw1.tokenizer import tokenize

# Standard BM25 hyperparameters required by the assignment.
K1 = 1.5  # Controls how quickly term frequency (tf) saturates.
B = 0.75  # Controls how strongly document length affects the score.


@dataclass(frozen=True)
class BM25Index:
    """In-memory inverted index and precomputed BM25 statistics.

    Attributes:
        postings: Maps each term to a list of (doc_id, tf) pairs.
            Each doc_id appears at most once per term's posting list.
        idf: Maps each term to its precomputed Lucene IDF value.
        doc_norms: List indexed by doc_id holding
            K1 * (1 - B + B * (|d| / avgdl)).
    """

    postings: dict[str, list[tuple[int, int]]]
    idf: dict[str, float]
    doc_norms: list[float]


def build_bm25_index(docs: list[str]) -> BM25Index:
    """Build a BM25 inverted index in a single pass over ``docs``.

    Document IDs are their list positions (docs[0] -> doc_id 0).
    Empty or punctuation-only documents still count toward N and avgdl.
    """
    if docs is None:
        raise ValueError("docs must be a list of strings, not None")

    postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
    doc_lengths: list[int] = []
    total_tokens = 0

    # Single pass over the corpus: tokenize, count terms, and populate postings.
    for doc_id, doc in enumerate(docs):
        if not isinstance(doc, str):
            raise TypeError(f"Expected document {doc_id} to be str, got {type(doc).__name__}")

        tokens = tokenize(doc)
        doc_len = len(tokens)
        doc_lengths.append(doc_len)
        total_tokens += doc_len

        term_counts = Counter(tokens)
        for term, tf in term_counts.items():
            postings[term].append((doc_id, tf))

    num_docs = len(doc_lengths)
    if num_docs == 0 or total_tokens == 0:
        return BM25Index(postings={}, idf={}, doc_norms=[])

    avgdl = total_tokens / num_docs

    # Precompute the length-normalization denominator part for each document.
    base_norm = K1 * (1.0 - B)
    length_scale = K1 * B / avgdl
    doc_norms = [base_norm + length_scale * doc_len for doc_len in doc_lengths]

    # Precompute Lucene IDF for every distinct term in the corpus.
    idf: dict[str, float] = {}
    for term, posting_list in postings.items():
        df = len(posting_list)  # n_t: number of documents containing this term.
        idf[term] = math.log((num_docs - df + 0.5) / (df + 0.5) + 1.0)

    return BM25Index(postings=dict(postings), idf=idf, doc_norms=doc_norms)


def search_bm25(index: BM25Index, query: str, k: int) -> list[tuple[int, float]]:
    """Return the top-k (doc_id, score) pairs matching ``query``.

    Results are ordered by score descending, with ties broken by lower doc_id.
    Only postings for distinct query terms are read, so documents sharing no
    term with the query are never visited or returned.
    """
    if not isinstance(query, str):
        raise TypeError(f"Expected query to be str, got {type(query).__name__}")
    if k <= 0:
        return []

    query_terms = set(tokenize(query))
    if not query_terms:
        return []

    postings = index.postings
    idf = index.idf
    doc_norms = index.doc_norms
    k1_plus_1 = K1 + 1.0

    # Accumulate scores only for documents that appear in matching posting lists.
    scores: dict[int, float] = {}
    for term in query_terms:
        posting_list = postings.get(term)
        if not posting_list:
            continue

        term_idf = idf[term]
        for doc_id, tf in posting_list:
            tf_scaled = tf * k1_plus_1
            contribution = term_idf * tf_scaled / (tf + doc_norms[doc_id])
            scores[doc_id] = scores.get(doc_id, 0.0) + contribution

    if not scores:
        return []

    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return ranked[:k]
