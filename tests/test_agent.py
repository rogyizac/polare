from types import SimpleNamespace

from polare.agent.agent import assist
from polare.agent.trust import brief_for_exam
from polare.contracts import TrustLevel


def _exam_with_marks(ledger):
    return ledger.all_marks[ledger.all_marks.exam_date >= ledger.as_of].exam_id.iloc[0]


def test_rules_brief(ledger):
    b = brief_for_exam(ledger, _exam_with_marks(ledger))
    assert b.cards and all(0 <= c.trust_score <= 1 for c in b.cards)
    assert b.generated_by == "rules"


def test_low_trust_marks_rarely_cancer(ledger):
    from polare.agent.trust import score_mark
    m = ledger.all_marks[ledger.all_marks.exam_date >= ledger.as_of].head(400)
    lv = [score_mark(ledger, r).trust_level for r in m.to_dict("records")]
    m = m.assign(lv=lv)
    assert m[m.lv == TrustLevel.LOW].hit.mean() < m[m.lv == TrustLevel.HIGH].hit.mean()


class FakeClient:
    """Mimics anthropic.Anthropic().messages.create: one tool call, then submit_brief."""

    def __init__(self, card):
        self.card, self.calls = card, 0
        self.messages = self

    def create(self, **kw):
        self.calls += 1
        if self.calls == 1:
            return SimpleNamespace(content=[SimpleNamespace(
                type="tool_use", id="t1", name="get_sensitivity", input={"vendor": self.card.vendor})])
        return SimpleNamespace(content=[SimpleNamespace(
            type="tool_use", id="t2", name="submit_brief",
            input={"summary": "LLM summary", "rationales": [
                {"vendor": self.card.vendor, "mark_id": self.card.mark_id, "rationale": "LLM text"}]})])


def test_llm_rewrites_text_not_trust(ledger):
    eid = _exam_with_marks(ledger)
    rules = brief_for_exam(ledger, eid)
    out = assist(ledger, eid, client=FakeClient(rules.cards[0]), provider="anthropic")
    assert out.summary == "LLM summary"
    assert out.cards[0].rationale == "LLM text"
    assert [c.trust_level for c in out.cards] == [c.trust_level for c in rules.cards]


class FakeOpenAI:
    """Mimics openai.OpenAI().chat.completions.create with function calling."""

    def __init__(self, card):
        self.card, self.calls = card, 0
        self.chat = SimpleNamespace(completions=self)

    def _call(self, cid, name, args):
        import json
        return SimpleNamespace(id=cid, type="function",
                               function=SimpleNamespace(name=name, arguments=json.dumps(args)))

    def create(self, **kw):
        self.calls += 1
        if self.calls == 1:
            calls = [self._call("c1", "get_vendor_trend", {"vendor": self.card.vendor})]
        else:
            assert kw["messages"][-1]["role"] == "tool"
            calls = [self._call("c2", "submit_brief", {"summary": "OpenAI summary", "rationales": [
                {"vendor": self.card.vendor, "mark_id": self.card.mark_id, "rationale": "OpenAI text"}]})]
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=None, tool_calls=calls))])


def test_openai_provider(ledger):
    eid = _exam_with_marks(ledger)
    rules = brief_for_exam(ledger, eid)
    out = assist(ledger, eid, client=FakeOpenAI(rules.cards[0]), provider="openai")
    assert out.summary == "OpenAI summary" and out.cards[0].rationale == "OpenAI text"
    assert [c.trust_level for c in out.cards] == [c.trust_level for c in rules.cards]


def test_falls_back_without_key(ledger, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    out = assist(ledger, _exam_with_marks(ledger))
    assert out.generated_by == "rules"
