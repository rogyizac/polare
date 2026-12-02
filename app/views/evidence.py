"""Evidence: the published literature behind Polare, and the starting knowledge for a new model."""

from __future__ import annotations

import streamlit as st

import state
import theme
from polare.agent import knowledge as kb
from views import vindr_sample


def _entry(e) -> str:
    url = kb.link(e)
    cite = theme.esc(kb.citation(e))
    head = f'<a class="pl-link" href="{theme.esc(url)}" target="_blank">{cite}</a>' if url else cite
    body = f"<div>{head}</div><div style='margin-top:6px'>{theme.esc(e.finding)}</div>"
    meta = [theme.esc(e.study)] if e.study else []
    if e.relevance:
        meta.append("Why it matters here: " + theme.esc(e.relevance))
    chips = "".join(theme.chip("Starting profile", strong=pr.model_class.replace("_", " "), title=pr.statement)
                    for pr in e.priors)
    return theme.card(body + (f'<div class="pl-row" style="margin-top:8px">{chips}</div>' if chips else ""),
                      "note", "<br>".join(meta))


def render() -> None:
    p = state.current()
    theme.title("Evidence", "Published work that supports the approach and gives a new model a starting profile "
                            "before any local outcome exists. Each entry was retrieved from PubMed or the "
                            "publisher and summarized; local results then confirm or contradict it.")
    vindr_sample.banner()
    if not p.kb:
        st.html(theme.card("The knowledge base is empty. Add verified entries to knowledge/evidence.json.", "note"))
    n_priors = sum(len(e.priors) for e in p.kb)
    theme.stats([("Publications", str(len(p.kb)), "verified entries"),
                 ("Usable as a starting profile", str(n_priors), "published strengths and weaknesses"),
                 ("Topics", str(len(kb.by_topic(p.kb))), "from dataset to monitoring")])
    for topic, entries in kb.by_topic(p.kb).items():
        theme.heading(f"{kb.TOPICS.get(topic, 'Other')} ({len(entries)})")
        cols = st.columns(2)
        for i, e in enumerate(sorted(entries, key=lambda x: -(x.year or 0))):
            cols[i % 2].html(_entry(e))

    gaps = kb.load_gaps()
    if gaps:
        theme.heading("What the literature does not settle")
        cols = st.columns(2)
        for i, g in enumerate(gaps):
            cols[i % 2].html(theme.card(f"<b>{theme.esc(g['topic'])}.</b> {theme.esc(g['note'])}", "moderate"))

    theme.heading("Look for new evidence on a model")
    st.html('<div class="pl-sub">Searches PubMed for candidate papers. Candidates are for a person to review: '
            'nothing enters the knowledge base automatically. Use generic terms only, never patient or site data.</div>')
    c1, c2 = st.columns([5, 1], vertical_alignment="bottom")
    query = c1.text_input("PubMed query", value="mammography artificial intelligence false positive breast density",
                          key="pubmed_query")
    if c2.button("Search", width="stretch"):
        st.session_state.pubmed_results = kb.search_pubmed(query)
        st.session_state.pubmed_ran = True
    if st.session_state.get("pubmed_ran"):
        results = st.session_state.get("pubmed_results") or []
        if not results:
            st.html(theme.card("No results, or PubMed is not reachable from this network.", "note"))
        known = {e.pmid for e in p.kb}
        st.html("".join(theme.card(
            f'<a class="pl-link" href="{theme.esc(r["url"])}" target="_blank">{theme.esc(r["title"])}</a>', "note",
            f'{theme.esc(r["authors"])} · {theme.esc(r["journal"])} {theme.esc(r["year"])} · PMID {theme.esc(r["pmid"])}'
            + (" · already in the knowledge base" if r["pmid"] in known else "")) for r in results))
    theme.footer()
