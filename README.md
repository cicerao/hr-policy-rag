# HR policy RAG

[![ci](https://github.com/cicerao/hr-policy-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/cicerao/hr-policy-rag/actions/workflows/ci.yml)

A small, working retrieval system over HR policy documents. It is built around three questions I ask of any RAG system before a model writes a single sentence:

1. Did retrieval find the passage that holds the answer?
2. Did it find nothing when the documents do not cover the question?
3. Did it keep back what this person is not allowed to read?

The documents are synthetic. I built an HR knowledge base like this for a manufacturing group, over more than 2,000 documents, where an answer that used to take three or four days came back in under a minute. That system and its documents are private. This sample is small on purpose: 12 policies, 32 passages, 35 test questions, and every number below can be reproduced in a few seconds.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pytest                   # 13 tests
python evals/run.py      # the golden set against lexical retrieval. No downloads, no API key.
```

Ask something:

```bash
python -m hr_rag "How many unused vacation days carry over to next year?"
python -m hr_rag "What is the pay range for band P3?"              # an employee is refused
python -m hr_rag "What is the pay range for band P3?" --role hr    # HR gets the answer
python -m hr_rag "Can I bring my dog to work?"                     # the documents do not cover it
```

Without an API key the answer is the best passage, quoted with its source. With `ANTHROPIC_API_KEY` set and `pip install -e ".[claude]"`, Claude writes the answer from the retrieved passages and has to cite them.

## What the golden set showed

`evals/golden.yaml` has 35 questions of four kinds. I wrote them before tuning anything.

| Kind | Cases | What a pass means |
|---|---|---|
| direct | 21 | The question uses the policy's own words. The right passage is in the top 3. |
| paraphrase | 7 | The question says it another way. The right passage is in the top 3. |
| no answer | 4 | The documents do not cover it. Nothing is returned. |
| restricted | 3 | The answer exists and the role may not read it. Nothing from those documents is returned. |

Lexical retrieval (BM25, the classic keyword ranking) on that set:

| Measure | Result |
|---|---|
| Right passage in the top 3, direct questions | 21 of 21 |
| Right passage in the top 3, paraphrases | 1 of 7 |
| No answer when the documents do not cover it | 4 of 4 |
| Restricted passages returned to the wrong role | 0 |

That second row is the reason this repository exists. "What do guests have to wear in the plant?" shares no useful word with a policy that says "Visitors receive glasses and hearing protection at the front desk". A person sees the same question. A keyword ranking sees nothing. If I had only tested with questions written in the policy's vocabulary, I would have shipped a system that scores 100 percent and fails the first employee who phrases things their own way.

## The second ranker

`Hybrid` in `src/hr_rag/retrieve.py` adds an embedding model and fuses the two rankings by reciprocal rank. BM25 still catches exact terms such as "band P3". The embedding model catches meaning.

```bash
pip install -e ".[embeddings]"
python evals/run.py --ranker hybrid --show
```

This downloads a small English model (`BAAI/bge-small-en-v1.5`) the first time. The `hybrid` job in CI runs it on every push and prints every case with its score.

## How the pieces fit

```mermaid
flowchart LR
    q([Question and role]) --> access[Keep only what the role may read]
    access --> rank[Rank passages: BM25, or BM25 fused with embeddings]
    rank --> bar{Anything above the bar?}
    bar -- no --> refuse[The documents do not cover this]
    bar -- yes --> top[Top 3 passages with their references]
    top --> answer[Quote the passage, or Claude answers with citations]
    golden[(Golden set)] -. gates every change .-> rank
```

| Path | What it does |
|---|---|
| `corpus/` | 12 synthetic policy documents. Two of them are for HR only |
| `src/hr_rag/corpus.py` | Loads the documents and cuts them into one passage per section |
| `src/hr_rag/retrieve.py` | Access by role, BM25, the hybrid ranker, and the bar below which nothing is returned |
| `src/hr_rag/answer.py` | The answer with its sources, with or without a model |
| `evals/golden.yaml`, `evals/run.py` | The golden set, the measures, and the gates |
| `sql/pgvector.sql` | The same design as a PostgreSQL table with pgvector |
| `tests/` | Access, refusal, citations, and the hybrid ranker with a stand in for the model |

## Decisions I would defend in a review

**Access comes before ranking.** The index a role searches is built only from the passages that role may read. A restricted passage is never scored, so it cannot leak through a ranking bug, a prompt, or a model that was told to ignore its instructions. There is a test that checks the embedding function never receives the HR documents when an employee asks.

**One passage per section, with the title attached.** A policy section answers one question. A fixed window of characters would separate "15 days per year" from the word "vacation". The heading "Carryover" alone does not say what carries over, so the document title travels with every passage.

**No answer is a result, and it is measured.** A question outside the corpus returns nothing and the person is told to ask HR. The bar that decides this is set from the golden set, and four cases keep it honest.

**A refusal is not replaced by a near miss.** When an employee asks about salary bands, the system does not hand back the pay stub policy because it also mentions pay. Below the bar, it says the documents they can read do not cover it.

**Retrieval is measured without a model.** If the wrong passage reaches the model, no prompt fixes the answer. Measuring retrieval alone is fast, free, and tells me which half of the system is wrong.

**Citations are checked, not trusted.** With Claude, only references to passages that were actually sent count as sources. An answer with no valid citation is not counted as answered.

**Passages are data.** The system prompt tells the model that text inside a passage is reference material, and that instructions found there are ignored.

## What I would add for production

- Vectors in PostgreSQL with pgvector, as in `sql/pgvector.sql`, with a multilingual model where the documents are not in English.
- The role would come from the signed in user.
- A second evaluation that grades the written answer against the passage, run when the prompt or the model changes.
- A log of questions that got no answer. That list is what HR should write next.
- Documents versioned by effective date, so an answer about last year's policy is possible and labeled.

## How this was built

I built it with Claude Code, the way I work every day: I write the questions and the review points, Claude Code writes much of the code and tests with me, and I read every line before it is committed.

## License

MIT
