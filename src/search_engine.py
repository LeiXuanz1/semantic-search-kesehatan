from bm25 import rank_bm25, split_query_terms
from embedding import encode_queries, load_model
from hybrid import reciprocal_rank_fusion
from indexing import load_index
from semantic_search import load_semantic_index, rank_semantic
from snippet import RE_SENTENCE_END, load_documents, make_snippet

METHODS = ["Semantic Search", "BM25", "Hybrid (RRF)"]


def load_search_engine():
    return {
        "index": load_index(),
        "semantic_index": load_semantic_index(),
        "model": load_model(),
        "docs": load_documents(),
    }


def closest_sentences(model, passages, query_vector):
    # untuk setiap potongan, pilih satu kalimat yang paling mirip dengan query
    sentences = [[s for s in RE_SENTENCE_END.split(passage) if s.strip()] for passage in passages]
    flat = [sentence for group in sentences for sentence in group]
    if not flat:
        return []
    vectors = model.encode(["passage: " + s for s in flat], normalize_embeddings=True)
    scores = vectors @ query_vector

    chosen = []
    start = 0
    for group in sentences:
        group_scores = scores[start:start + len(group)]
        chosen.append(group[int(group_scores.argmax())])
        start += len(group)
    return chosen


def search(engine, query, method="Semantic Search", k=5):
    index = engine["index"]
    docs = engine["docs"]
    query_terms, unknown_terms = split_query_terms(query, index)

    bm25_ranking = rank_bm25(query, index, k=None)
    bm25_ranks = {doc_id: rank for rank, (doc_id, _) in enumerate(bm25_ranking, start=1)}

    semantic_ranks, passages, query_vector = {}, {}, None
    if method != "BM25":
        query_vector = encode_queries(engine["model"], [query])[0]
        semantic_ranking = rank_semantic(query_vector, engine["semantic_index"], k=None)
        semantic_ranks = {doc_id: rank for rank, (doc_id, _, _) in enumerate(semantic_ranking, start=1)}
        passages = {doc_id: text for doc_id, _, text in semantic_ranking}

    if method == "Semantic Search":
        ranked = [(doc_id, score) for doc_id, score, _ in semantic_ranking][:k]
    elif method == "BM25":
        ranked = bm25_ranking[:k]
    elif method == "Hybrid (RRF)":
        ranked = reciprocal_rank_fusion([list(bm25_ranks), list(semantic_ranks)])[:k]
    else:
        raise ValueError("Metode tidak dikenal: " + method)

    if method == "BM25":
        snippets = [make_snippet(docs[doc_id]["content"], query_terms) for doc_id, _ in ranked]
    else:
        snippets = closest_sentences(engine["model"], [passages[doc_id] for doc_id, _ in ranked], query_vector)

    results = []
    for rank, ((doc_id, score), snippet) in enumerate(zip(ranked, snippets), start=1):
        doc = docs[doc_id]
        results.append({
            "rank": rank,
            "doc_id": doc_id,
            "title": doc["title"],
            "url": doc["url"],
            "category": doc["topic_category"],
            "score": score,
            "snippet": snippet,
            "passage": passages.get(doc_id, ""),
            "bm25_rank": bm25_ranks.get(doc_id),
            "semantic_rank": semantic_ranks.get(doc_id),
        })
    return {"query_terms": query_terms, "unknown_terms": unknown_terms, "results": results}
