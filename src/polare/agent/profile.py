"""Reliability profile: the template of what each model can and cannot be relied on for.

Built from three things, in this order of authority:
1. Local subgroup results (evaluation.scan): strengths and weaknesses that survived
   false-discovery control, in plain words, with the numbers behind them.
2. Version changes: marks per exam shift the day a new version goes live, a full year
   before outcomes can confirm whether accuracy changed.
3. Published priors (knowledge base): the starting profile of a model with little local
   data. Each prior is checked against local results and labeled confirmed,
   contradicted, not observed, or untested.

Each statement has a `line` (one plain sentence, no statistics) and `why` rows (the counts
behind it); see wording.py. A model that names no finding type keeps what it finds and
misses by type in `found_by_type`, apart from its strengths and weaknesses: that type comes
from the report and pathology, so it says what the model's silence is worth and nothing
about one of its marks.

Everything here is deterministic. The LLM may rewrite the summary, never a statement.
"""

from __future__ import annotations

import math
from typing import Optional

from polare.agent import wording as W
from polare.agent.evaluation import MARK_ONLY, TYPES, Evaluator, p_rate_ratio
from polare.contracts import (
    EvidenceEntry,
    EvidenceSource,
    LiteraturePrior,
    Localization,
    ModelProfile,
    ModelSpec,
    ProfileStatement,
    SubgroupResult,
    WhyRow,
)
from polare.data import parameters as P
from polare.data.models import get_model, other_models

MAX_STRENGTHS, MAX_WEAKNESSES = 6, 7
NESTED = 0.70   # a subgroup this much inside another one tells the same story
PLURAL = {"mass": "masses", "calcification": "calcifications", "asymmetry": "asymmetries",
          "architectural_distortion": "architectural distortions"}
LOCAL_METRIC = {"sensitivity": "sensitivity", "false_positive": "fp_per_exam", "precision": "mark_precision"}
RECORD = "Exams here with a known 12-month outcome. The difference holds at a 1% false-discovery rate."


def pct(x: float) -> str:
    return "<1%" if 0 < x < 0.01 else f"{x:.0%}"


def type_label(t: Optional[str]) -> str:
    return (t or "").replace("_", " ")


def marks_noun(spec: ModelSpec, ftype: Optional[str] = None) -> str:
    if ftype:
        return f"{type_label(ftype)} marks"
    return "hot spots" if spec.localization == Localization.GRADCAM else "marks"


# ---------------------------------------------------------------- local statements

def _effect(r: SubgroupResult) -> float:
    """One scale for ranking: log rate ratio, or four times the sensitivity gap."""
    if r.metric == "sensitivity":
        size = 4 * abs(r.rate - r.rest_rate)
    else:
        size = abs(math.log(max(r.rate, 1e-3) / max(r.rest_rate, 1e-3)))
    return min(size, 4.0) * math.log10(r.n + 1)


def describe(spec: ModelSpec, r: SubgroupResult, params, extra: Optional[SubgroupResult] = None) -> str:
    """One subgroup result in plain words."""
    k, n = int(r.k), r.n
    if r.metric == "sensitivity" and r.parameter == "finding_type":
        return (f"Finds {PLURAL.get(r.value, r.value)} in {pct(r.rate)} of cases ({k} of {n}), "
                f"against {pct(r.rest_rate)} for other cancers.")
    phrase = P.context_phrase(r.parameter, r.value, params)
    if r.metric == "sensitivity":
        what = PLURAL.get(r.finding_type, "cancers")
        return f"Finds {pct(r.rate)} of {what} {phrase} ({k} of {n}), against {pct(r.rest_rate)} otherwise."
    noun = marks_noun(spec, r.finding_type)
    if r.metric == "mark_precision":
        text = (f"{noun.capitalize()} {phrase}: {pct(r.rate)} were on a cancer ({k} of {n:,}), "
                f"against {pct(r.rest_rate)} otherwise.")
        if extra and extra.rest_rate > 0:
            text += f" That is {extra.rate / extra.rest_rate:.1f} times the false marks per exam."
        return text
    ratio = r.rate / r.rest_rate if r.rest_rate else float("inf")
    more = f"{ratio:.1f} times as many" if ratio >= 1 else f"{1 / max(ratio, 1e-6):.1f} times fewer"
    return (f"{more.capitalize()} false {noun} per exam {phrase}: "
            f"{r.rate:.2f} against {r.rest_rate:.2f} ({n:,} exams).")


def _other_name(spec: ModelSpec) -> str:
    others = other_models(spec.model_id)
    return others[0].label if len(others) == 1 else "another model"


def found_words(r: SubgroupResult, params) -> str:
    """Sensitivity in words: what a model finds or misses, and where."""
    verb = W.finds(r.rate) if r.rate >= r.rest_rate else W.misses(r.rate)
    if r.parameter == "finding_type":
        return f"{verb} {PLURAL.get(r.value, r.value)}" + (" than other cancers" if verb.endswith("more") else "")
    where = P.context_phrase(r.parameter, r.value, params, short=True)
    return f"{verb} {PLURAL.get(r.finding_type, 'cancers')} {where}"


def statement_line(spec: ModelSpec, r: SubgroupResult, params, burden: bool = False) -> str:
    """One subgroup result as a line of at most nine words, with no statistics.
    `burden` = the subgroup also carries more (or fewer) false marks per exam."""
    if r.metric == "sensitivity":
        verb = W.finds(r.rate) if r.rate >= r.rest_rate else W.misses(r.rate)
        return W.fit(W.sentence(found_words(r, params)), W.sentence(f"{verb} cancers in this group"))
    noun = marks_noun(spec, r.finding_type)
    if r.parameter == "score_band":
        band = r.value.split(" ")[0]
        return W.fit(W.sentence(f"{band}-score {noun} {W.are_cancer(r.rate)}"),
                     W.sentence(f"{band}-score marks {W.are_cancer(r.rate)}"))
    better = (r.rate < r.rest_rate) if r.metric == "fp_per_exam" else (r.rate > r.rest_rate)
    if r.parameter == "agreement":
        size = ("Far more" if r.rate >= 3 * r.rest_rate else "More") if better else "Less"
        return f"{size} reliable when {_other_name(spec)} agrees."
    phrase = P.context_phrase(r.parameter, r.value, params, short=True)
    if burden or r.metric == "fp_per_exam":
        count = "Fewer" if better else "Many"
        return W.fit(f"{count} false {noun} {phrase}.", f"{count} false {noun} in this group.")
    change = "more" if better else "less"
    return W.fit(f"{noun.capitalize()} are {change} reliable {phrase}.", f"{noun.capitalize()}: {change} reliable {phrase}.",
                 f"{noun.capitalize()} are {change} reliable in this group.")


def statement_why(ev: Evaluator, spec: ModelSpec, r: SubgroupResult, params,
                  extra: Optional[SubgroupResult] = None) -> list[WhyRow]:
    """The counts behind a line: this subgroup, everything else, and where the record comes from."""
    k, n, rest_k = int(r.k), r.n, round(r.rest_rate * r.rest_n)
    noun = marks_noun(spec, r.finding_type)
    here = P.context_phrase(r.parameter, r.value, params)
    if r.parameter == "agreement" and r.value == "both":
        here = f"when {_other_name(spec)} flags the same area"
    here = here[0].upper() + here[1:]
    if r.metric == "sensitivity" and r.parameter == "finding_type":
        pairs = [(PLURAL.get(r.value, r.value).capitalize(), "Marked " + W.tally(k, n)),
                 ("Other cancers", "Marked " + W.tally(rest_k, r.rest_n))]
    elif r.metric == "sensitivity":
        what = PLURAL.get(r.finding_type, "cancers")
        pairs = [(here, "Marked " + W.tally(k, n, what)), ("Otherwise", "Marked " + W.tally(rest_k, r.rest_n, what))]
    elif r.metric == "mark_precision":
        pairs = [(here, W.tally(k, n, f"{noun} were on a cancer")), ("Otherwise", W.tally(rest_k, r.rest_n))]
        if extra:
            pairs.append((f"False {noun} per exam", f"{extra.rate:.2f} against {extra.rest_rate:.2f} otherwise"))
    else:
        typed = {"finding_type": r.finding_type} if r.finding_type else {}
        hit, placed = ev.mark_counts(spec.model_id, None, **typed, **{r.parameter: r.value})
        short = P.context_phrase(r.parameter, r.value, params, short=True)
        pairs = [(here, f"{r.rate:.2f} false {noun} per exam, across {n:,} exams"),
                 ("Otherwise", f"{r.rest_rate:.2f} false {noun} per exam"),
                 ("On a cancer", W.tally(hit, placed, f"{noun} {short}") if placed else "")]
    return W.rows(*pairs, ("Record", RECORD))


def _overlap(ev: Evaluator, a: SubgroupResult, b: SubgroupResult) -> float:
    """Share of the smaller subgroup's exams that also sit in the other one."""
    ex = ev.ledger.exams
    if a.parameter not in ex or b.parameter not in ex:
        return 0.0
    in_a, in_b = ex[a.parameter] == a.value, ex[b.parameter] == b.value
    smaller = min(int(in_a.sum()), int(in_b.sum()))
    return float((in_a & in_b).sum()) / smaller if smaller else 0.0


def _prune(ev: Evaluator, found: list[SubgroupResult]) -> tuple[list[SubgroupResult], dict]:
    """Remove rows that repeat a story another row already tells. Returns rows and merged extras."""
    def same(a, b, *fields):
        return all(getattr(a, f) == getattr(b, f) for f in fields)

    keep = list(found)
    # density A-D repeats dense / non-dense when the grouped row is flagged
    keep = [r for r in keep if not (r.parameter == "density" and any(
        o.parameter == "density_group" and same(r, o, "metric", "finding_type") for o in found))]
    # score band and agreement hold for every finding type: say it once
    keep = [r for r in keep if not (r.parameter in MARK_ONLY and r.finding_type is not None)]
    # a general row and typed rows for the same subgroup: keep the general one when the effect is
    # spread over finding types, the strongest typed one when a single type carries it
    for r in list(keep):
        if r.finding_type is None and r.parameter not in MARK_ONLY + ["finding_type"]:
            typed = sorted((o for o in keep if o.finding_type is not None
                            and same(r, o, "metric", "parameter", "value", "verdict")), key=_effect, reverse=True)
            if typed and (len(typed) == 1 or _effect(typed[0]) >= 1.5 * _effect(r)):
                keep = [o for o in keep if o is not r and o not in typed[1:]]
            elif typed:
                keep = [o for o in keep if o not in typed]
    # nested subgroups (lumpectomy patients are post-surgical): keep the stronger effect
    def family(r):
        return "sensitivity" if r.metric == "sensitivity" else "marks"

    keep.sort(key=_effect, reverse=True)
    out: list[SubgroupResult] = []
    for r in keep:
        if not any(same(r, o, "finding_type", "verdict") and family(r) == family(o) and r.parameter != o.parameter
                   and _overlap(ev, r, o) >= NESTED for o in out):
            out.append(r)
    # false marks per exam folds into the precision row for the same subgroup
    extras = {}
    for r in list(out):
        if r.metric == "fp_per_exam":
            twin = next((o for o in out if o.metric == "mark_precision"
                         and same(r, o, "finding_type", "parameter", "value", "verdict")), None)
            if twin:
                extras[id(twin)] = r
                out.remove(r)
    return out, extras


def result_group(r: SubgroupResult) -> dict:
    """Ledger filters for the past cases behind a subgroup result (see agent/similar.py)."""
    if r.parameter == "finding_type":
        return {"finding_type": r.value}
    return {r.parameter: r.value, **({"finding_type": r.finding_type} if r.finding_type else {})}


def _typed_from_outcome(spec: ModelSpec, r: SubgroupResult) -> bool:
    """A finding-type result for a model that names no type: the type comes from the report and pathology."""
    return (not spec.reports_finding_type and r.metric == "sensitivity"
            and (r.parameter == "finding_type" or r.finding_type is not None))


def local_statements(ev: Evaluator, model_id: str) -> dict[str, list[ProfileStatement]]:
    """Scan results that survived, in plain words: `strength`, `weakness` and `by_type` (see module docstring)."""
    spec, params = get_model(model_id), ev.ledger.parameters
    found = [r for r in ev.scan(model_id) if r.verdict in ("strength", "weakness")]
    rows, extras = _prune(ev, found)
    out = {"strength": [], "weakness": [], "by_type": []}
    for r in rows:
        extra, by_type = extras.get(id(r)), _typed_from_outcome(spec, r)
        why = statement_why(ev, spec, r, params, extra)
        if by_type:
            why.insert(-1, WhyRow(label="Finding type", text=f"From the report and pathology. {spec.label} names "
                                  f"none, so this says what its silence is worth, not what a {marks_noun(spec)[:-1]} means."))
        out["by_type" if by_type else r.verdict].append(ProfileStatement(
            kind=r.verdict, metric=r.metric, finding_type=r.finding_type, parameter=r.parameter, value=r.value,
            line=statement_line(spec, r, params, burden=extra is not None), why=why, group=result_group(r),
            text=describe(spec, r, params, extra), rate=r.rate, rest_rate=r.rest_rate, n=r.n,
            source=EvidenceSource.LOCAL, status="established", targets=[f"{r.parameter}={r.value}"]))
    return {"strength": out["strength"][:MAX_STRENGTHS], "weakness": out["weakness"][:MAX_WEAKNESSES],
            "by_type": out["by_type"]}


# ---------------------------------------------------------------- version changes

def version_changes(ev: Evaluator, model_id: str) -> list[ProfileStatement]:
    spec = get_model(model_id)
    live = [v for v in spec.versions if ev.marks_per_exam(model_id, v.version)[1] > 0]
    out = []
    for prev, cur in zip(live, live[1:]):
        for t in [None] + (TYPES if spec.reports_finding_type else []):
            (c1, e1), (c2, e2) = ev.marks_per_exam(model_id, prev.version, t), ev.marks_per_exam(model_id, cur.version, t)
            a, b = c1 / e1, c2 / e2
            if p_rate_ratio(c2, e2, c1, e1) < 0.001 and (b >= 1.25 * a or b <= 0.8 * a):
                out.append(ProfileStatement(
                    kind="change", metric="marks_per_exam", finding_type=t, parameter="model_version",
                    value=cur.version, rate=round(b, 4), rest_rate=round(a, 4), n=e2,
                    line=f"{'Fewer' if b < a else 'More'} {marks_noun(spec, t)} since version {cur.version}.",
                    why=W.rows(("Per exam", f"{a:.2f} before, {b:.2f} since {cur.effective:%b %Y}"),
                               ("What is known", f"The count changed the day {cur.version} went live. "
                                                 "Its accuracy follows as outcomes mature.")),
                    text=f"Since {cur.version} ({cur.effective:%b %Y}): {marks_noun(spec, t)} per exam "
                         f"{'fell' if b < a else 'rose'} from {a:.2f} to {b:.2f}. Known at once from the "
                         f"inference log; accuracy for {cur.version} follows as outcomes mature."))
    typed = [s for s in out if s.finding_type]
    return typed or out   # a typed change explains the overall one


def changed_types(profile: ModelProfile) -> set[Optional[str]]:
    """Finding types whose behavior shifted with the current version: do not pool versions for these."""
    return {s.finding_type for s in profile.changes if s.value == profile.version}


# ---------------------------------------------------------------- published priors

def warns(s: ProfileStatement) -> bool:
    """Does a published prior describe a weakness (as opposed to a strength)?"""
    return s.direction == ("higher" if s.metric == "false_positive" else "lower")


def fits(s: ProfileStatement, attrs: dict) -> bool:
    """Does a statement's subgroup match this exam or mark?"""
    return any(str(attrs.get(t.split("=")[0])) == t.split("=", 1)[1] for t in s.targets)


def prior_targets(pr: LiteraturePrior, keys: list[str]) -> list[tuple[str, str]]:
    """Map a published subgroup onto this site's data model. Empty = not in the data model yet."""
    if pr.parameter == "density":
        if set(pr.values) == {"C", "D"}:
            return [("density_group", P.DENSE)]
        return [("density", v) for v in pr.values]
    if pr.parameter == "finding_type":
        return [("finding_type", v) for v in pr.values]
    if pr.parameter in ("implants", "post_surgical"):
        return [(pr.parameter, "yes")]
    if pr.parameter == "has_prior":
        return [("has_prior", "no")] if "no" in pr.values else []
    if pr.parameter == "age_band":
        return [("age_band", v) for v in pr.values]
    return [(pr.parameter, v) for v in pr.values] if pr.parameter in keys else []


def _check_prior(ev: Evaluator, spec: ModelSpec, pr: LiteraturePrior):
    metric, targets = LOCAL_METRIC.get(pr.metric), prior_targets(pr, ev.ledger.keys)
    if metric is None or not targets:
        return "untested", None, targets
    ftype = pr.finding_type if (metric == "sensitivity" or spec.reports_finding_type) else None
    results = []
    for param, value in targets:
        if param == "finding_type":
            results.append(ev.result(spec.model_id, "sensitivity", None, "finding_type", value)
                           if metric == "sensitivity" else None)
        else:
            results.append(ev.result(spec.model_id, metric, ftype, param, value))
    results = [r for r in results if r is not None and r.verdict != "insufficient"]
    if not results:
        return "untested", None, targets
    r = max(results, key=lambda x: x.n)
    if r.verdict == "neutral":
        return "not_observed", r, targets
    expected_worse = (pr.direction == "higher") if pr.metric == "false_positive" else (pr.direction == "lower")
    return ("confirmed" if (r.verdict == "weakness") == expected_worse else "contradicted"), r, targets


def prior_statements(ev: Evaluator, model_id: str, kb: list[EvidenceEntry]) -> list[ProfileStatement]:
    from polare.agent.knowledge import priors_for
    spec = get_model(model_id)
    out = []
    for entry, pr in priors_for(kb, spec.literature_class):
        status, r, targets = _check_prior(ev, spec, pr)
        out.append(ProfileStatement(
            kind="prior", metric=pr.metric, finding_type=pr.finding_type, parameter=pr.parameter,
            value=", ".join(pr.values), text=pr.statement, rate=r.rate if r else None,
            rest_rate=r.rest_rate if r else None, n=r.n if r else None, source=EvidenceSource.LITERATURE,
            status=status, direction=pr.direction, targets=[f"{p}={v}" for p, v in targets], references=[entry.id]))
    order = {"confirmed": 0, "contradicted": 1, "not_observed": 2, "untested": 3}
    return sorted(out, key=lambda s: order[s.status])


# ---------------------------------------------------------------- the profile

def build_profile(ev: Evaluator, model_id: str, kb: Optional[list[EvidenceEntry]] = None) -> ModelProfile:
    spec, L = get_model(model_id), ev.ledger
    ran = L.world.ai_exams[(L.world.ai_exams.model_id == model_id) & L.world.ai_exams.exam_id.isin(L.exams.exam_id)]
    version = ran.merge(L.exams[["exam_id", "exam_date"]], on="exam_id").sort_values("exam_date").model_version.iat[-1] \
        if len(ran) else spec.versions[-1].version
    found = local_statements(ev, model_id)
    overall = [ev.sensitivity(model_id), ev.mark_precision(model_id), ev.fp_per_exam(model_id)]
    priors = prior_statements(ev, model_id, kb or [])
    n_exams = int((ev.model_exams.model_id == model_id).sum())
    n_cancers = overall[0].n
    current_n = int(((ev.model_exams.model_id == model_id) & (ev.model_exams.model_version == version)).sum())

    if n_exams == 0:
        summary = (f"{spec.label} has no exams with a known 12-month outcome yet. Until local results exist, "
                   f"its profile rests on {len(priors)} published findings.")
    else:
        confirmed = sum(s.status == "confirmed" for s in priors)
        summary = (f"{n_exams:,} exams with a known 12-month outcome and {n_cancers} cancers. "
                   f"{spec.label} marked {pct(overall[0].value)} of those cancers; {pct(overall[1].value)} of its "
                   f"{marks_noun(spec)} were on a cancer, with {overall[2].value:.2f} false {marks_noun(spec)} per exam. "
                   f"Version {version} accounts for {current_n:,} of those exams.")
        if priors:
            summary += f" {confirmed} of {len(priors)} published findings are confirmed here so far."
    return ModelProfile(model_id=model_id, version=version, as_of=L.as_of.date(), n_exams=n_exams,
                        n_cancers=n_cancers, overall=overall, strengths=found["strength"],
                        weaknesses=found["weakness"], found_by_type=found["by_type"],
                        changes=version_changes(ev, model_id), priors=priors, summary=summary)


def build_profiles(ev: Evaluator, kb: Optional[list[EvidenceEntry]] = None) -> dict[str, ModelProfile]:
    return {m.model_id: build_profile(ev, m.model_id, kb) for m in ev.ledger.world.models}
