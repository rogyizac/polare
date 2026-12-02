import json
from types import SimpleNamespace

import pandas as pd

from polare.agent.agent import assist
from polare.agent.assist import NUDGE_T, brief_for_exam, score_mark
from polare.contracts import EvidenceSource, TrustLevel
from polare.pipeline import build


def _exam_with_marks(pipe):
    L = pipe.ledger
    unread = L.exams.loc[L.exams.status == "unread", "exam_id"]
    counts = L.marks[L.marks.exam_id.isin(unread)].groupby("exam_id").size()
    return counts.idxmax()


def test_rules_brief(pipe):
    b = brief_for_exam(pipe.evaluator, _exam_with_marks(pipe), pipe.profiles)
    assert b.cards and all(0 <= c.trust_score <= 1 for c in b.cards)
    assert b.generated_by == "rules" and all(c.evidence and c.message for c in b.cards)
    assert all("BI-RADS" not in c.message for c in b.cards)          # decision support only


def test_low_trust_marks_are_rarely_cancer_and_high_trust_often(world, pipe):
    """Score marks whose outcome the ledger has NOT seen yet, then grade them with the answer key."""
    L, truth = pipe.ledger, world.sim_truth()
    m = L.marks[L.marks.status == "awaiting_outcome"].head(1500)
    levels = [score_mark(pipe.evaluator, r, pipe.profiles[r["model_id"]]).trust_level for r in m.to_dict("records")]
    cancer_side = [truth[e]["cancer"] and truth[e]["laterality"] == lat for e, lat in zip(m.exam_id, m.laterality)]
    d = pd.DataFrame({"level": levels, "hit": cancer_side})
    low, high = d[d.level == TrustLevel.LOW].hit.mean(), d[d.level == TrustLevel.HIGH].hit.mean()
    assert (d.level == TrustLevel.LOW).mean() > 0.5       # most marks can step back
    assert low < 0.03 and high > 0.25 and high > 10 * low


def test_brief_nudges_only_when_a_mark_is_highly_reliable(pipe):
    L = pipe.ledger
    unread = L.exams.loc[L.exams.status == "unread", "exam_id"]
    briefs = [brief_for_exam(pipe.evaluator, e, pipe.profiles) for e in unread.head(150)]
    for b in briefs:
        assert (b.nudge is not None) == any(c.trust_score >= NUDGE_T for c in b.cards)
    assert any(b.nudge for b in briefs) and any(not b.nudge for b in briefs)


def test_cold_start_model_gets_a_neutral_card(world):
    early = build(world=world, as_of="2025-05-01", kb=[])
    L = early.ledger
    m = L.marks[(L.marks.model_id == "model_b") & (L.marks.status == "unread")].iloc[0].to_dict()
    card = score_mark(early.evaluator, m, early.profiles["model_b"])
    assert card.trust_level == TrustLevel.MODERATE and card.trust_score == 0.5 and not card.evidence
    assert "No track record" in card.message
    a = L.marks[(L.marks.model_id == "model_a") & (L.marks.status == "unread")].iloc[0].to_dict()
    assert score_mark(early.evaluator, a, early.profiles["model_a"]).evidence[0].source == EvidenceSource.LOCAL


class FakeClient:
    """Mimics anthropic.Anthropic().messages.create: one tool call, then submit_brief."""

    def __init__(self, card):
        self.card, self.calls = card, 0
        self.messages = self

    def create(self, **kw):
        self.calls += 1
        if self.calls == 1:
            return SimpleNamespace(content=[SimpleNamespace(
                type="tool_use", id="t1", name="get_sensitivity", input={"model_id": self.card.model_id})])
        return SimpleNamespace(content=[SimpleNamespace(
            type="tool_use", id="t2", name="submit_brief",
            input={"summary": "LLM summary", "messages": [
                {"model_id": self.card.model_id, "mark_id": self.card.mark_id, "message": "LLM text"}]})])


def test_llm_rewrites_text_not_trust(pipe):
    eid = _exam_with_marks(pipe)
    rules = brief_for_exam(pipe.evaluator, eid, pipe.profiles)
    out = assist(pipe.evaluator, eid, pipe.profiles, client=FakeClient(rules.cards[0]), provider="anthropic")
    assert out.summary == "LLM summary" and out.cards[0].message == "LLM text"
    assert [(c.trust_level, c.trust_score) for c in out.cards] == [(c.trust_level, c.trust_score) for c in rules.cards]


class FakeOpenAI:
    """Mimics openai.OpenAI().chat.completions.create with function calling."""

    def __init__(self, card):
        self.card, self.calls = card, 0
        self.chat = SimpleNamespace(completions=self)

    def _call(self, cid, name, args):
        return SimpleNamespace(id=cid, type="function",
                               function=SimpleNamespace(name=name, arguments=json.dumps(args)))

    def create(self, **kw):
        self.calls += 1
        if self.calls == 1:
            calls = [self._call("c1", "get_model_profile", {"model_id": self.card.model_id})]
        else:
            assert kw["messages"][-1]["role"] == "tool" and "strengths" in kw["messages"][-1]["content"]
            calls = [self._call("c2", "submit_brief", {"summary": "OpenAI summary", "messages": [
                {"model_id": self.card.model_id, "mark_id": self.card.mark_id, "message": "OpenAI text"}]})]
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=None, tool_calls=calls))])


def test_openai_provider(pipe):
    eid = _exam_with_marks(pipe)
    rules = brief_for_exam(pipe.evaluator, eid, pipe.profiles)
    out = assist(pipe.evaluator, eid, pipe.profiles, client=FakeOpenAI(rules.cards[0]), provider="openai")
    assert out.summary == "OpenAI summary" and out.cards[0].message == "OpenAI text"
    assert [c.trust_level for c in out.cards] == [c.trust_level for c in rules.cards]


def test_falls_back_without_key(pipe, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    out = assist(pipe.evaluator, _exam_with_marks(pipe), pipe.profiles)
    assert out.generated_by == "rules"
