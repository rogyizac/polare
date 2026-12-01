from polare.agent import knowledge as kb


def test_knowledge_base_is_valid_and_documented():
    entries = kb.load_kb()
    assert len({e.id for e in entries}) == len(entries)
    for e in entries:
        assert e.topic in kb.TOPICS and e.finding and (e.pmid or e.url or e.doi), e.id
        assert e.source != "pubmed" or (e.pmid and e.pmid.isdigit()), e.id
    doc = kb.DOC_PATH
    assert doc.exists(), "missing docs/knowledge-base.md: run `make kb`"
    assert doc.read_text() == kb.render_markdown(entries), "docs/knowledge-base.md is stale: run `make kb`"


def test_pubmed_search_fails_quietly_offline(monkeypatch):
    def boom(*a, **k):
        raise OSError("offline")
    monkeypatch.setattr(kb.urllib.request, "urlopen", boom)
    assert kb.search_pubmed("anything") == []
