"""Knowledge base: published evidence the agent can lean on before local data exists.

`knowledge/evidence.json` holds verified publications. Some carry machine-usable
`priors` ("lower sensitivity in dense breasts") that become the foundational profile of
a new model. As local outcomes accumulate, each prior is marked confirmed, contradicted
or not observed (see profile.py): published evidence is a starting point, never the verdict.

`search_pubmed` lets the agent look for new papers about a model. Results are
candidates for a person to review; nothing enters the knowledge base automatically.

Run `python -m polare.agent.knowledge` to regenerate docs/knowledge-base.md from the JSON.
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Optional

from polare.contracts import EvidenceEntry, LiteraturePrior

ROOT = Path(__file__).resolve().parents[3]
KB_PATH = ROOT / "knowledge" / "evidence.json"
DOC_PATH = ROOT / "docs" / "knowledge-base.md"
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"

TOPICS = {
    "dataset": "Dataset",
    "ai_screening_performance": "AI performance in screening",
    "subgroup_performance": "Performance by patient and exam characteristics",
    "automation_bias": "Automation bias",
    "alert_fatigue_cad": "False marks and reading burden",
    "open_source_models": "Open-source models",
    "saliency_explainability": "Saliency maps and Grad-CAM",
    "report_structuring_llm": "Structuring free-text reports",
    "monitoring_drift": "Monitoring after deployment",
    "interval_cancers": "Interval cancers",
    "multi_ai": "Using more than one AI model",
    "risk_and_codes": "Clinical history from diagnosis and procedure codes",
}


def load_kb(path: Path | str = KB_PATH) -> list[EvidenceEntry]:
    p = Path(path)
    if not p.exists():
        return []
    return [EvidenceEntry.model_validate(e) for e in json.loads(p.read_text()).get("entries", [])]


def load_gaps(path: Path | str = KB_PATH) -> list[dict]:
    """Questions the literature search could not answer: where local data is the only evidence."""
    p = Path(path)
    return json.loads(p.read_text()).get("gaps", []) if p.exists() else []


def priors_for(entries: list[EvidenceEntry], literature_class: str) -> list[tuple[EvidenceEntry, LiteraturePrior]]:
    """Published strengths and weaknesses that apply to one class of model."""
    return [(e, pr) for e in entries for pr in e.priors if pr.model_class in (literature_class, "any_ai")]


def by_topic(entries: list[EvidenceEntry]) -> dict[str, list[EvidenceEntry]]:
    out = {t: [e for e in entries if e.topic == t] for t in TOPICS}
    other = [e for e in entries if e.topic not in TOPICS]
    return {**{t: es for t, es in out.items() if es}, **({"other": other} if other else {})}


def citation(e: EvidenceEntry) -> str:
    parts = [e.authors, e.title.rstrip(".") + ".", " ".join(str(x) for x in [e.journal, e.year] if x) + "."]
    return " ".join(p for p in parts if p and p != ".")


def link(e: EvidenceEntry) -> Optional[str]:
    return e.url or (f"https://pubmed.ncbi.nlm.nih.gov/{e.pmid}/" if e.pmid else
                     f"https://doi.org/{e.doi}" if e.doi else None)


def render_markdown(entries: list[EvidenceEntry], gaps: Optional[list[dict]] = None) -> str:
    gaps = load_gaps() if gaps is None else gaps
    lines = ["# Knowledge base", "",
             "Supporting literature for Polare, generated from `knowledge/evidence.json` "
             "(`python -m polare.agent.knowledge`). Do not edit by hand.", "",
             "Every entry was retrieved from PubMed or the publisher page and summarized in our own words. "
             "Entries marked *prior* also feed a model's starting profile before local data exists.", ""]
    for topic, items in by_topic(entries).items():
        lines += [f"## {TOPICS.get(topic, 'Other')}", ""]
        for e in sorted(items, key=lambda x: (-(x.year or 0), x.id)):
            ref = f"[{citation(e)}]({link(e)})" if link(e) else citation(e)
            ids = ", ".join(x for x in [f"PMID {e.pmid}" if e.pmid else "", f"doi:{e.doi}" if e.doi else ""] if x)
            lines += [f"**{e.id}**{' · *prior*' if e.priors else ''}", "", f"{ref} {ids}".strip(), ""]
            if e.study:
                lines += [f"- Study: {e.study}"]
            lines += [f"- Finding: {e.finding}"]
            if e.relevance:
                lines += [f"- Why it matters here: {e.relevance}"]
            for pr in e.priors:
                lines += [f"- Prior ({pr.model_class.replace('_', ' ')}): {pr.statement}"]
            lines += [""]
    if gaps:
        lines += ["## What the literature does not settle", "",
                  "Found while searching PubMed in December 2026. These are the places where a site's own "
                  "ledger is the only evidence.", ""]
        lines += [f"- **{g['topic']}.** {g['note']}" for g in gaps] + [""]
    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------- literature search (candidates only)

def _get(endpoint: str, params: dict, timeout: float) -> dict:
    url = EUTILS + endpoint + "?" + urllib.parse.urlencode({**params, "retmode": "json", "tool": "polare"})
    with urllib.request.urlopen(url, timeout=timeout) as r:   # noqa: S310 (fixed https host)
        return json.loads(r.read().decode())


def search_pubmed(query: str, max_results: int = 8, timeout: float = 8.0) -> list[dict]:
    """Candidate papers from PubMed for a model name or topic. Returns [] when offline.
    Send only generic terms: never patient data or anything that identifies the site."""
    try:
        ids = _get("esearch.fcgi", {"db": "pubmed", "term": query, "retmax": max_results, "sort": "relevance"},
                   timeout)["esearchresult"]["idlist"]
        if not ids:
            return []
        summary = _get("esummary.fcgi", {"db": "pubmed", "id": ",".join(ids)}, timeout)["result"]
    except Exception as e:   # no network, rate limit, schema change
        print(f"[knowledge] PubMed search unavailable: {e}")
        return []
    out = []
    for pmid in ids:
        s = summary.get(pmid, {})
        authors = [a.get("name", "") for a in s.get("authors", [])]
        out.append({"pmid": pmid, "title": s.get("title", ""), "journal": s.get("source", ""),
                    "year": (s.get("pubdate", "") or "")[:4],
                    "authors": ", ".join(authors[:3]) + (", et al." if len(authors) > 3 else ""),
                    "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"})
    return out


def main() -> None:
    entries = load_kb()
    DOC_PATH.parent.mkdir(exist_ok=True)
    DOC_PATH.write_text(render_markdown(entries))
    print(f"wrote {DOC_PATH.relative_to(ROOT)} ({len(entries)} entries)")


if __name__ == "__main__":
    main()
