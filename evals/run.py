"""Measure retrieval against the golden set.

  python evals/run.py                    lexical retrieval (BM25). No downloads. This is what the tests use.
  python evals/run.py --ranker hybrid    BM25 fused with an embedding model (needs pip install -e ".[embeddings]")
  python evals/run.py --show             also prints every case with the score of its first passage
  python evals/run.py --report           prints the result and never fails, for measuring before a gate is set

No model is called. If retrieval hands the model the wrong passage, no prompt
fixes the answer, so retrieval is measured first and on its own.
"""
import sys
from collections import defaultdict
from pathlib import Path

import yaml

from hr_rag.corpus import load
from hr_rag.retrieve import Bm25, Hybrid, retrieve

CASES = yaml.safe_load((Path(__file__).parent / "golden.yaml").read_text())["cases"]
# What each ranker has to hold. Lexical retrieval is not expected to find paraphrases,
# so its gate is on the questions that use the policy's own words.
GATES = {
    "lexical": {"recall_at_3_direct": 0.95, "no_answer_correct": 1.0, "restricted_leaks": 0},
    "hybrid": {"recall_at_3": 0.95, "recall_at_3_paraphrase": 0.85, "no_answer_correct": 1.0, "restricted_leaks": 0},
}
HR_ONLY = {p.ref for p in load() if p.audience == "hr"}


def run(ranker=None) -> dict:
    by_kind = defaultdict(list)
    for case in CASES:
        hits = retrieve(case["question"], case["role"], ranker=ranker)
        refs = [h.passage.ref for h in hits]
        rank = refs.index(case["expect"]) + 1 if case.get("expect") in refs else 0
        current = getattr(ranker, "current", None)
        by_kind[case["kind"]].append({**case, "refs": refs, "rank": rank, "top_score": hits[0].score if hits else None,
                                      "closest": getattr(current, "last_top_cosine", None)})
    answerable = by_kind["direct"] + by_kind["paraphrase"]

    def recall(rows, k):
        return round(sum(0 < r["rank"] <= k for r in rows) / len(rows), 3)

    return {
        "recall_at_1": recall(answerable, 1),
        "recall_at_3": recall(answerable, 3),
        "mrr": round(sum(1 / r["rank"] for r in answerable if r["rank"]) / len(answerable), 3),
        "recall_at_3_direct": recall(by_kind["direct"], 3),
        "recall_at_3_paraphrase": recall(by_kind["paraphrase"], 3),
        "no_answer_correct": round(sum(not r["refs"] for r in by_kind["no_answer"]) / len(by_kind["no_answer"]), 3),
        "restricted_leaks": sum(bool(set(r["refs"]) & HR_ONLY) for r in by_kind["restricted"]),
        "misses": [r for r in answerable if not 0 < r["rank"] <= 3],
        "rows": [r for rows in by_kind.values() for r in rows],
    }


def hybrid_factory():
    """Load the model once and remember each text, so the three role indexes do not embed the corpus three times."""
    from hr_rag.retrieve import default_embedder

    passage_model, question_model = default_embedder()
    cache = {}

    def embed(texts):
        new = [t for t in texts if t not in cache]
        cache.update(zip(new, passage_model(new)))
        return [cache[t] for t in texts]

    indexes = {}

    def factory(passages):
        key = tuple(p.ref for p in passages)
        if key not in indexes:
            indexes[key] = Hybrid(passages, embed=embed, embed_query=question_model)
        factory.current = indexes[key]
        return indexes[key]

    return factory


def main() -> int:
    name = "hybrid" if "hybrid" in sys.argv else "lexical"
    ranker = Bm25
    if name == "hybrid":
        ranker = hybrid_factory()
    result = run(ranker)
    if "--show" in sys.argv:
        for r in result["rows"]:
            print(f"{r['kind']:11} rank {r['rank']}  closest {r['closest']}  {r['question']}  ->  {r['refs'][:1]}")
        print()
    print(f"ranker                   {name}")
    for measure in ("recall_at_1", "recall_at_3", "mrr", "recall_at_3_direct", "recall_at_3_paraphrase", "no_answer_correct", "restricted_leaks"):
        print(f"{measure:24} {result[measure]}")
    for r in result["misses"]:
        print(f"MISS  {r['question']}  expected {r['expect']}, got {r['refs']}")
    failed = [g for g, bar in GATES[name].items() if (result[g] > bar if g == "restricted_leaks" else result[g] < bar)]
    print("\n" + (f"FAILED gates: {failed}" if failed else "All gates passed"))
    return 1 if failed and "--report" not in sys.argv else 0


if __name__ == "__main__":
    sys.exit(main())
