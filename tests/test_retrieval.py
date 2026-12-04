import pytest

from evals.run import GATES, run
from hr_rag.answer import NO_ANSWER, SYSTEM, answer, build_prompt
from hr_rag.corpus import load
from hr_rag.retrieve import Bm25, Hybrid, readable, retrieve, tokens


def test_every_section_becomes_one_passage_with_its_title():
    passages = load()
    assert len(passages) == 32 and len({p.ref for p in passages}) == 32
    carryover = next(p for p in passages if p.ref == "vacation#Carryover")
    assert carryover.searchable.startswith("Vacation policy. Carryover.")


def test_access_is_applied_before_anything_is_ranked():
    assert all(p.audience == "all" for p in readable("employee"))
    assert any(p.audience == "hr" for p in readable("hr"))
    # The index an employee searches was never given the HR passages.
    assert "salary-bands" not in {p.doc_id for p in Bm25(readable("employee")).passages}
    with pytest.raises(ValueError):
        readable("contractor")


def test_restricted_answer_is_refused_and_not_replaced_by_a_near_miss():
    question = "What is the pay range for band P3?"
    assert retrieve(question, "employee") == []
    assert answer(question, "employee").text == NO_ANSWER
    assert answer(question, "hr").sources[0] == "salary-bands#Band structure"


def test_question_outside_the_corpus_gets_no_answer():
    result = answer("Can I bring my dog to work?", "employee")
    assert not result.answered and result.sources == []


def test_answer_without_a_model_quotes_the_passage_and_its_source():
    result = answer("How many unused vacation days carry over to next year?", "employee")
    assert result.text.startswith("Up to 5 unused vacation days") and result.text.endswith("[vacation#Carryover]")


def test_light_stemming_matches_singular_and_plural():
    assert tokens("How many days accrued?") == tokens("day accrue")


def test_lexical_retrieval_holds_its_gates():
    result = run(Bm25)
    assert result["recall_at_3_direct"] >= GATES["lexical"]["recall_at_3_direct"]
    assert result["no_answer_correct"] == 1.0 and result["restricted_leaks"] == 0


CONCEPTS = {"guests": 0, "visitors": 0, "wear": 1, "glasses": 1, "paycheck": 2, "paid": 2}


def fake_embed(texts):
    """Stands in for the model: words that mean the same thing share a direction."""
    return [[sum(word in t.lower() for word, axis in CONCEPTS.items() if axis == i) + 0.01 for i in range(3)] for t in texts]


def test_hybrid_finds_a_paraphrase_that_shares_no_words():
    question = "What do guests have to wear in the plant?"
    assert retrieve(question, "employee") == []  # lexical alone finds nothing
    hits = retrieve(question, "employee", ranker=lambda passages: Hybrid(passages, embed=fake_embed))
    assert hits[0].passage.ref == "ppe#Visitors"


def test_hybrid_only_embeds_what_the_role_may_read():
    seen = []

    def spy(texts):
        seen.extend(texts)
        return fake_embed(texts)

    retrieve("What is the pay range for band P3?", "employee", ranker=lambda passages: Hybrid(passages, embed=spy))
    assert not any("Salary bands" in t or "Disciplinary" in t for t in seen)


class FakeClaude:
    def __init__(self, text):
        self.text, self.messages, self.sent = text, self, None

    def create(self, **kwargs):
        self.sent = kwargs
        return type("Reply", (), {"content": [type("Block", (), {"type": "text", "text": self.text})()]})()


def test_with_a_model_only_citations_of_sent_passages_count():
    client = FakeClaude("Up to 5 days carry over [vacation#Carryover]. Also see [made-up#Source].")
    result = answer("How many unused vacation days carry over to next year?", "employee", client)
    assert result.sources == ["vacation#Carryover"] and result.answered
    assert client.sent["system"] == SYSTEM and "[vacation#Carryover]" in client.sent["messages"][0]["content"]


def test_an_answer_with_no_valid_citation_is_not_counted_as_answered():
    client = FakeClaude("You get 30 days, trust me.")
    assert not answer("How many unused vacation days carry over to next year?", "employee", client).answered


def test_the_model_is_never_called_when_nothing_was_retrieved():
    client = FakeClaude("anything")
    assert answer("Can I bring my dog to work?", "employee", client).text == NO_ANSWER and client.sent is None


def test_prompt_carries_the_reference_of_each_passage():
    hits = retrieve("What is the night shift premium?", "employee")
    assert build_prompt("q", hits).startswith("Passages:\n\n[night-shift#Premium]")


def test_keyword_ranking_gets_no_vote_when_it_found_nothing_solid():
    # "paycheck" appears in no passage title, so BM25 is weak here and the embedding order stands alone.
    index = Hybrid(readable("employee"), embed=fake_embed)
    hits = index.search("When does my paycheck arrive?")
    assert hits and "paid" in hits[0].passage.text.lower()
