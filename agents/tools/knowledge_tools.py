import re

from langchain_core.tools import tool

from agents.config import KNOWLEDGE_DIR

_sections_cache = None
_vectorizer = None
_matrix = None


def _sections():
    global _sections_cache
    if _sections_cache is not None:
        return _sections_cache

    sections = []
    for md_path in sorted(KNOWLEDGE_DIR.glob("*.md")):
        text = md_path.read_text(encoding="utf-8")
        meta = {}
        body = text
        match = re.match(r"^---\n(.*?)\n---\n", text, flags=re.DOTALL)
        if match:
            for line in match.group(1).splitlines():
                if ":" in line:
                    key, value = line.split(":", 1)
                    meta[key.strip()] = value.strip()
            body = text[match.end():]
        chunks = re.split(r"\n## ", body)
        title_block = chunks[0].strip().splitlines()
        base_title = meta.get("title", md_path.stem)
        for i, chunk in enumerate(chunks):
            chunk = chunk.strip()
            if not chunk:
                continue
            heading = (
                chunk.splitlines()[0].strip()
                if i > 0
                else (title_block[0] if title_block else base_title)
            )
            content = "\n".join(chunk.splitlines()[1:]).strip() if i > 0 else chunk
            sections.append(
                {
                    "source": meta.get("source", str(md_path.name)),
                    "title": f"{base_title} - {heading}" if i > 0 else base_title,
                    "claim": meta.get("claim", ""),
                    "content": content[:1200],
                }
            )
    _sections_cache = sections
    return sections


def _get_index():
    global _vectorizer, _matrix
    if _matrix is None:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity

        _vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        corpus = [
            f"{s['title']} {s['claim']} {s['content']}"
            for s in _sections()
        ]
        _matrix = _vectorizer.fit_transform(corpus)
        _get_index.similarity = cosine_similarity
    return _vectorizer, _matrix, _get_index.similarity


@tool
def search_rehab_evidence(query: str) -> dict:
    """Search the curated rehabilitation knowledge base using TF-IDF ranked
    semantic-ish matching.

    Use for clinical background on post-arthroplasty knee rehabilitation.
    Returns passages with their source attached. Do not state medical facts
    without a matching passage here or from another tool.
    """
    vectorizer, matrix, similarity = _get_index()
    query_vec = vectorizer.transform([query])
    scores = similarity(query_vec, matrix).flatten()

    ranked = sorted(
        zip(scores, _sections()), key=lambda pair: pair[0], reverse=True
    )
    results = [
        {
            "source": s["source"],
            "title": s["title"],
            "claim": s["claim"],
            "relevance_score": round(float(score), 3),
            "excerpt": s["content"],
        }
        for score, s in ranked[:3]
        if score > 0.01
    ]
    return {"query": query, "results": results}


KNOWLEDGE_TOOLS = [search_rehab_evidence]
