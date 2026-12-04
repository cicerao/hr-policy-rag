"""Find the passages that can support an answer, for the person who is asking.

Order matters here. Access is applied first, so a passage the role may not
read is never ranked, never scored, and never near the model. Ranking comes
second. The decision to answer at all comes last.
"""
import math
import re
from collections import Counter
from dataclasses import dataclass

from .corpus import Passage, load

ROLES = {"employee": {"all"}, "supervisor": {"all"}, "hr": {"all", "hr"}}
STOPWORDS = set("a an and are as at be by can do does for from how i if in is it many much my of on or the to "
                "what when which who will with you your we our get have has need there this that long".split())
MIN_SCORE = 4.0    # BM25 below this: no shared vocabulary worth answering from. Set from evals/golden.yaml.
MIN_COSINE = 0.62  # cosine below this: no passage close in meaning. Set from evals/golden.yaml.


def tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [_stem(w) for w in words if w not in STOPWORDS]


def _stem(word: str) -> str:
    """A light stem, so "days" finds "day" and "accrued" finds "accrue"."""
    if len(word) <= 3:
        return word
    return re.sub(r"(ing|ed|es|s)$", "", word).rstrip("e") or word


@dataclass(frozen=True)
class Hit:
    passage: Passage
    score: float


class Bm25:
    """BM25 over the passages one role may read. Small enough to read in a minute."""

    def __init__(self, passages: list[Passage], k1: float = 1.5, b: float = 0.75):
        self.passages, self.k1, self.b = passages, k1, b
        self.docs = [Counter(tokens(p.searchable)) for p in passages]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.average = sum(self.lengths) / max(len(self.docs), 1)
        seen = Counter(term for d in self.docs for term in d)
        self.idf = {t: math.log(1 + (len(self.docs) - n + 0.5) / (n + 0.5)) for t, n in seen.items()}

    def search(self, question: str) -> list[Hit]:
        hits = self.rank(question)
        return hits if hits and hits[0].score >= MIN_SCORE else []

    def rank(self, question: str) -> list[Hit]:
        query = tokens(question)
        hits = []
        for passage, doc, length in zip(self.passages, self.docs, self.lengths):
            score = sum(
                self.idf[t] * doc[t] * (self.k1 + 1) / (doc[t] + self.k1 * (1 - self.b + self.b * length / self.average))
                for t in query if t in doc)
            if score > 0:
                hits.append(Hit(passage, round(score, 3)))
        return sorted(hits, key=lambda h: -h.score)


class Hybrid:
    """BM25 and an embedding model, fused by rank.

    BM25 finds the passage that uses the person's words. The embedding model
    finds the passage that means the same thing in other words. Reciprocal
    rank fusion needs no tuning between two scores on different scales: a
    passage ranked high by either list comes out high.

    embed is any function from a list of texts to a list of vectors, so the
    model can be swapped and the tests can run without one.
    """

    def __init__(self, passages: list[Passage], embed=None, embed_query=None, rrf_k: int = 60):
        self.passages, self.rrf_k = passages, rrf_k
        self.lexical = Bm25(passages)
        if embed is None:
            embed, embed_query = default_embedder()
        # Some models are trained with a short instruction in front of the question and none in front of the passage.
        self.embed, self.embed_query = embed, embed_query or embed
        self.vectors = [_unit(v) for v in self.embed([p.searchable for p in passages])]
        self.last_top_cosine = None

    def search(self, question: str) -> list[Hit]:
        query = _unit(self.embed_query([question])[0])
        cosine = [sum(a * b for a, b in zip(query, v)) for v in self.vectors]
        dense_order = sorted(range(len(self.passages)), key=lambda i: -cosine[i])
        self.last_top_cosine = round(cosine[dense_order[0]], 3) if dense_order else None
        lexical_hits = self.lexical.rank(question)
        lexical_order = [self.passages.index(h.passage) for h in lexical_hits]
        if not (lexical_hits and lexical_hits[0].score >= MIN_SCORE) and not (dense_order and cosine[dense_order[0]] >= MIN_COSINE):
            return []
        # A ranker with nothing to say does not get a vote. When no passage shares enough
        # words with the question, the keyword order is noise, and meaning decides alone.
        confident = bool(lexical_hits) and lexical_hits[0].score >= MIN_SCORE
        fused = Counter()
        for order in ((dense_order, lexical_order) if confident else (dense_order,)):
            for rank, i in enumerate(order, start=1):
                fused[i] += 1 / (self.rrf_k + rank)
        return [Hit(self.passages[i], round(cosine[i], 3)) for i, _ in fused.most_common()]


def _unit(vector) -> list[float]:
    values = [float(x) for x in vector]
    norm = math.sqrt(sum(x * x for x in values)) or 1.0
    return [x / norm for x in values]


def default_embedder(model: str = "BAAI/bge-small-en-v1.5"):
    """A small English model that runs on a laptop CPU. Needs pip install -e ".[embeddings]".

    Returns two functions: one for passages and one for questions.
    """
    from fastembed import TextEmbedding

    encoder = TextEmbedding(model_name=model)
    return (lambda texts: list(encoder.embed(list(texts)))), (lambda texts: list(encoder.query_embed(list(texts))))


def readable(role: str, passages: list[Passage] | None = None) -> list[Passage]:
    if role not in ROLES:
        raise ValueError(f"unknown role: {role!r}. Known roles: {sorted(ROLES)}")
    return [p for p in (passages if passages is not None else load()) if p.audience in ROLES[role]]


def retrieve(question: str, role: str, k: int = 3, ranker=None) -> list[Hit]:
    """The top k passages for this role, or an empty list when nothing clears the bar.

    ranker is a class built from the passages this role may read: Bm25 or Hybrid.
    """
    passages = readable(role)
    return (ranker or Bm25)(passages).search(question)[:k]
