"""Reading-time assist: how far to rely on each AI mark on this exam. Rules decide; the LLM only rewords.

For one mark, "marks like this" is narrowed step by step, and a step is taken only while
at least MIN_N past marks remain, so every number quoted is backed by real history:

  model -> score band -> finding type (if the model names one) -> did the other model
  flag the same area -> exam context that the subgroup scan found to matter (at most two)

  p            = share of those past marks that were on a cancer, pulled toward the parent step
  trust_score  = p / (p + baseline), baseline = share of ALL past AI marks that were on a cancer
                 so 0.5 means "as reliable as the average AI mark"

What the radiologist reads (see wording.py): each mark and each exam note carries a `line`,
one plain sentence with no statistics that gives the single fact behind the level, and `why`
rows with the counts, opened on request. A hot spot from a model that names no finding type
is reasoned about with score, agreement and exam context only, never with a finding type.
Each also carries a `group`: the ledger filters behind its counts, so the past cases
themselves can be opened (see similar.py).

Versions are pooled unless the profile shows the current version changed behavior for that
finding type. A model with no local history gets a neutral card and its published priors.
Nothing here states a diagnosis or a BI-RADS assessment: the radiologist decides.
"""

from __future__ import annotations

import math
import re
from typing import Optional

import pandas as pd

from polare.agent import wording as W
from polare.agent.evaluation import MIN_CANCERS, Evaluator, shrink, wilson
from polare.agent.profile import (
    PLURAL,
    changed_types,
    fits,
    found_words,
    marks_noun,
    pct,
    result_group,
    statement_line,
    type_label,
    warns,
)
from polare.contracts import (
    BlindSpot,
    Evidence,
    EvidenceSource,
    ExamBrief,
    ModelProfile,
    ModelSpec,
    SubgroupResult,
    TrustCard,
    TrustLevel,
    WhyRow,
)
from polare.data import parameters as P
from polare.data.models import get_model, label

HIGH_T, LOW_T = 0.75, 0.35   # trust_score cut points: about 3x and about half the baseline
NUDGE_T = 0.85               # only a mark this reliable interrupts a radiologist who chose not to see AI
MIN_N = 25                   # past marks needed before a narrower group is used
MAX_CONTEXT = 2              # exam-context steps per mark
SILENCE_COUNTS = 0.60        # another model's silence is given as a reason only if it finds this share
HEADLINE = {TrustLevel.HIGH: "Worth a close look", TrustLevel.MODERATE: "Mixed record",
            TrustLevel.LOW: "Low yield here"}
SCORE_WORDS = {"low": "score under 40", "mid": "score 40 to 70", "high": "score 70 or higher"}
MARKED_AS = {"mass": "marked as a mass", "calcification": "marked as calcifications",
             "asymmetry": "marked as an asymmetry", "architectural_distortion": "marked as architectural distortion"}
UNTESTED = " Published evidence; not yet testable here."


def _level(score: float) -> TrustLevel:
    return TrustLevel.HIGH if score >= HIGH_T else TrustLevel.LOW if score < LOW_T else TrustLevel.MODERATE


def _others(ev: Evaluator, model_id: str, exam_id: str) -> list[str]:
    ai = ev.ledger.world.ai_exams
    return [m for m in ai.loc[ai.exam_id == exam_id, "model_id"] if m != model_id]


def _ftype(mark: dict) -> Optional[str]:
    return mark["finding_type"] if mark["finding_type"] != "unknown" else None


def _join(words: list[str]) -> str:
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def _both(n_others: int) -> str:
    return "Both models" if n_others == 1 else "Several models"


# ---------------------------------------------------------------- one mark: the level

def _context_steps(ev: Evaluator, mark: dict) -> list[tuple[str, str]]:
    """Exam attributes that the scan found to change how often this model's marks are right
    (precision) or how many false marks it places (burden), strongest first."""
    ftype = _ftype(mark)
    hits = {}
    for r in ev.scan(mark["model_id"]):
        if (r.metric in ("mark_precision", "fp_per_exam") and r.verdict in ("strength", "weakness")
                and r.parameter in ev.ledger.keys
                and r.finding_type in (ftype, None) and str(mark.get(r.parameter)) == r.value):
            size = abs(math.log(max(r.rate, 1e-3) / max(r.rest_rate, 1e-3))) + (0.5 if r.finding_type else 0)
            hits[r.parameter] = max(hits.get(r.parameter, 0), size)
    if "density_group" in hits:
        hits.pop("density", None)
    return [(p, str(mark[p])) for p in sorted(hits, key=hits.get, reverse=True)]


def _narrow(ev: Evaluator, mark: dict, version: Optional[str]):
    """Walk from the whole model to the narrowest group that still has MIN_N past marks."""
    model_id = mark["model_id"]
    steps = [("score_band", mark["score_band"])]
    if mark["finding_type"] != "unknown":
        steps.append(("finding_type", mark["finding_type"]))
    if mark["agreement"] != "single":
        steps.append(("agreement", mark["agreement"]))
    k, n = ev.mark_counts(model_id, version)
    p, used, context_used = shrink(k, n, ev.baseline), {}, 0
    for col, val in steps + _context_steps(ev, mark):
        is_context = col in ev.ledger.keys
        if is_context and context_used >= MAX_CONTEXT:
            break
        kk, nn = ev.mark_counts(model_id, version, **used, **{col: val})
        if nn < MIN_N or (is_context and nn > 0.9 * n):   # too little history, or it does not narrow anything
            continue
        p, k, n = shrink(kk, nn, p), kk, nn
        used[col] = val
        context_used += is_context
    return k, n, p, used


def _stratum(ev: Evaluator, used: dict) -> str:
    """The group of past marks in plain words: type, score, exam context, then agreement."""
    parts = []
    if "finding_type" in used:
        parts.append(type_label(used["finding_type"]))
    if "score_band" in used:
        parts.append(f"{used['score_band'].split(' ')[0]} score")
    for col, val in used.items():
        if col in ev.ledger.keys:
            phrase = P.context_phrase(col, val, ev.ledger.parameters).removeprefix("in ").removeprefix("with ")
            parts.append(re.sub(r"\s*\([^)]*\)$", "", phrase))
    if "agreement" in used:
        parts.append("another model agrees" if used["agreement"] == "both" else "no other model agrees")
    return ", ".join(parts) or "all marks"


# ---------------------------------------------------------------- one mark: the other model

def _silent_models(ev: Evaluator, mark: dict) -> list[str]:
    """Other models that ran on this exam and marked nothing on this breast."""
    if mark["agreement"] != "only":
        return []
    marks = ev.ledger.marks
    same_breast = marks[(marks.exam_id == mark["exam_id"]) & (marks.laterality == mark["laterality"])]
    return [m for m in _others(ev, mark["model_id"], mark["exam_id"]) if not (same_breast.model_id == m).any()]


def _finds(ev: Evaluator, model_id: str, ftype: Optional[str]) -> Evidence:
    """How much of this kind of cancer a model marks: what its silence is worth."""
    return ev.sensitivity(model_id, finding_type=ftype) if ftype else ev.sensitivity(model_id)


def _weak_types(ev: Evaluator, model_id: str) -> list[SubgroupResult]:
    """Finding types a model misses more often, weakest first."""
    return sorted((r for r in ev.scan(model_id) if r.metric == "sensitivity" and r.verdict == "weakness"
                   and r.parameter == "finding_type"), key=lambda r: r.rate)


def _silence_note(ev: Evaluator, mark: dict) -> str:
    """What the other model's silence on this area is worth, as a sentence for the full message."""
    ftype = _ftype(mark)
    what = PLURAL.get(ftype, "cancers")
    for other in _silent_models(ev, mark):
        s = _finds(ev, other, ftype)
        if s.n < MIN_CANCERS:
            continue
        if s.value < SILENCE_COUNTS:
            return f" {label(other)} is silent, but it finds only {pct(s.value)} of {what}, so that says little."
        if s.value >= 0.80:
            return f" {label(other)} is silent here and finds {pct(s.value)} of {what}."
    return ""


def _quiet_model(ev: Evaluator, mark: dict) -> str:
    """A model that marked nothing on this breast and finds enough such cancers for that to count."""
    for other in _silent_models(ev, mark):
        s = _finds(ev, other, _ftype(mark))
        if s.n >= MIN_CANCERS and s.value >= SILENCE_COUNTS:
            return label(other)
    return ""


def _other_model_rows(ev: Evaluator, mark: dict) -> list[tuple[str, str]]:
    """Why rows: what each other model did on this exam and what that is worth."""
    ftype, silent, out = _ftype(mark), _silent_models(ev, mark), []
    what = PLURAL.get(ftype, "cancers")
    for other in _others(ev, mark["model_id"], mark["exam_id"]):
        if mark["agreement"] == "both":
            text = "Flags the same area."
        elif other not in silent:
            text = "Marked this breast, but not this area."
        else:
            s = _finds(ev, other, ftype)
            text = "No mark on this breast. " + (
                f"It finds {W.tally(round(s.value * s.n), s.n, what)}." if s.n >= MIN_CANCERS
                else f"Too few {what} here yet to say what that is worth.")
            weak = [] if ftype else [PLURAL.get(r.value, r.value) for r in _weak_types(ev, other)]
            if weak:
                text += f" Fewer for {_join(weak)}."
        out.append((f"{label(other)} on this exam", text))
    return out


# ---------------------------------------------------------------- one mark: the line and the why

def _context_fact(ev: Evaluator, mark: dict, used: dict, verdict: str) -> str:
    """The strongest exam-context reason behind this mark's level, in the profile's own words.
    For a mark with a finding type, only a result established for that type counts: "many false
    marks in dense breasts" is carried by calcification marks and says nothing about a mass mark."""
    spec, ftype = get_model(mark["model_id"]), _ftype(mark)
    best, best_size, burden = None, 0.0, False
    for col in (c for c in used if c in ev.ledger.keys):
        found = {m: ev.result(spec.model_id, m, ftype, col, used[col]) for m in ("fp_per_exam", "mark_precision")}
        for r in found.values():
            if r is None or r.verdict != verdict:
                continue
            size = abs(math.log(max(r.rate, 1e-3) / max(r.rest_rate, 1e-3)))
            if size > best_size:
                fp = found["fp_per_exam"]
                best, best_size, burden = r, size, fp is not None and fp.verdict == verdict
    return statement_line(spec, best, ev.ledger.parameters, burden=burden) if best else ""


def _line(ev: Evaluator, mark: dict, used: dict, level: TrustLevel, k: int, n: int) -> str:
    """The single fact behind the level, most specific first: agreement, exam context, then the score."""
    noun, band = marks_noun(get_model(mark["model_id"])), mark["score_band"].split(" ")[0].capitalize()
    often = W.are_cancer(k / n)
    by_score = W.fit(f"{band}-score {noun} like this {often}.", f"{band}-score {noun} {often}.")
    if mark["agreement"] == "both" and level != TrustLevel.LOW:
        both = f"{_both(len(_others(ev, mark['model_id'], mark['exam_id'])))} flag this spot"
        return f"{both}, with a high score." if band == "High" else f"{both}."
    if level == TrustLevel.HIGH:
        return by_score if band == "High" else (_context_fact(ev, mark, used, "strength") or by_score)
    fact = _context_fact(ev, mark, used, "weakness")
    if fact:
        return fact
    quiet = _quiet_model(ev, mark) if level == TrustLevel.LOW else ""
    return W.fit(f"{band} score, and {quiet} marked nothing here.", by_score) if quiet else by_score


def _like_this(ev: Evaluator, mark: dict, used: dict) -> str:
    """What 'marks like this' means, spelled out for the why rows."""
    others = _others(ev, mark["model_id"], mark["exam_id"])
    who = label(others[0]) if len(others) == 1 else "Another model"
    parts = []
    if "score_band" in used:
        parts.append(SCORE_WORDS[used["score_band"].split(" ")[0]])
    if "finding_type" in used:
        parts.append(MARKED_AS.get(used["finding_type"], type_label(used["finding_type"])))
    if "agreement" in used:
        parts.append(f"{who} flags the same area" if used["agreement"] == "both" else f"{who} did not mark the same area")
    parts += [P.context_phrase(c, v, ev.ledger.parameters) for c, v in used.items() if c in ev.ledger.keys]
    return W.sentence(", ".join(parts)) if parts else "Every past mark from this model."


def _at_density(ev: Evaluator, mark: dict, used: dict, version: Optional[str], n: int) -> list[tuple[str, str]]:
    """Why row: the same count narrowed to this exam's breast density, when density is not already part of
    what "like this" means."""
    density = str(mark.get("density"))
    if density not in P.VALUE_ORDER["density"] or "density" in used:
        return []
    k_d, n_d = ev.mark_counts(mark["model_id"], version, **used, density=density)
    if n_d == 0 or n_d == n:
        return []
    few = "" if n_d >= MIN_N else ". Too few to weigh on their own"
    return [(f"At density {density}", W.tally(k_d, n_d, "were on a cancer") + few)]


def _published(profile: Optional[ModelProfile], mark: dict) -> list[str]:
    """Published weaknesses that fit this exam and cannot be tested locally yet."""
    if profile is None:
        return []
    return [s.text for s in profile.priors
            if s.status == "untested" and s.metric in ("false_positive", "precision") and warns(s) and fits(s, mark)]


def score_mark(ev: Evaluator, mark: dict, profile: Optional[ModelProfile] = None) -> TrustCard:
    model_id, spec = mark["model_id"], get_model(mark["model_id"])
    ftype, noun = _ftype(mark), marks_noun(spec)
    current = mark["model_version"]
    all_k, all_n = ev.mark_counts(model_id)
    cur_n = ev.mark_counts(model_id, current)[1]

    version = None   # pool versions unless this finding type changed with the current one
    if profile is not None and (ftype in changed_types(profile) or None in changed_types(profile)):
        if ev.mark_counts(model_id, current, **({"finding_type": ftype} if ftype else {}))[1] >= MIN_N:
            version = current
    source = (EvidenceSource.NONE if all_n < MIN_N else
              EvidenceSource.EARLIER_VERSION if cur_n == 0 else EvidenceSource.LOCAL)
    published = _published(profile, mark)
    published_rows = [("Published, not yet testable here", text) for text in published[:2]]
    base = dict(exam_id=mark["exam_id"], model_id=model_id, model_version=current, mark_id=mark["mark_id"],
                agreement=mark["agreement"], cautions=[text + UNTESTED for text in published])

    if source == EvidenceSource.NONE:   # cold start: no local history worth quoting
        return TrustCard(**base, trust_level=TrustLevel.MODERATE, trust_score=0.5, historical_rate=ev.baseline,
                         stratum="no local history yet", headline="No track record here yet",
                         line="No track record here yet.",
                         why=W.rows(("Local record", f"{spec.label} has too few exams with a known outcome."),
                                    ("Until then", "Read it as you would any unproven aid."), *published_rows),
                         message=f"No track record here yet: {spec.label} has too few exams with a known outcome. "
                                 "Read it as you would any unproven aid."
                                 + (" " + published[0] + UNTESTED if published else ""), evidence=[])

    k, n, p, used = _narrow(ev, mark, version)
    g = max(ev.baseline, 1e-6)
    score = round(p / (p + g), 3)
    level = _level(score)
    stratum = _stratum(ev, used)
    scope = f"{spec.label} {version}" if version else f"{spec.label}, all versions"
    lo, hi = (round(v, 4) for v in wilson(k, n))
    message = (f"{HEADLINE[level]}: {k} of {n:,} similar {spec.label} {noun} were on a cancer ({stratum})."
               + _silence_note(ev, mark))
    newer = []
    if source == EvidenceSource.EARLIER_VERSION:
        message += f" Version {current} is new: this record is from earlier versions."
        newer = [("Version", f"{current} is new. This record is from earlier versions.")]
    why = W.rows(
        (f"{noun.capitalize()} like this", W.tally(k, n, "were on a cancer")),
        *_at_density(ev, mark, used, version, n),
        (f"All {spec.label} {version + ' ' if version else ''}{noun}", W.tally(*ev.mark_counts(model_id, version))),
        ("Like this means", _like_this(ev, mark, used)),
        *_other_model_rows(ev, mark), *newer, *published_rows,
        ("Record", f"{scope}. Exams here with a known 12-month outcome. 95% interval {lo:.1%} to {hi:.1%}."))
    evidence = [Evidence(metric="mark_precision", context=f"{scope} · {stratum}", value=round(k / n, 4),
                         ci_low=lo, ci_high=hi, n=n, source=source),
                Evidence(metric="baseline_precision_all_marks", context="all models, all marks",
                         value=round(g, 4), ci_low=round(g, 4), ci_high=round(g, 4), n=len(ev.marks))]
    return TrustCard(**base, trust_level=level, trust_score=score, historical_rate=round(min(p, 1.0), 4),
                     stratum=stratum, headline=HEADLINE[level], line=_line(ev, mark, used, level, k, n), why=why,
                     group={**used, **({"model_version": version} if version else {})},
                     message=message, evidence=evidence)


# ---------------------------------------------------------------- one exam: what the AI may miss

def _context_spot(ev: Evaluator, name: str, r: SubgroupResult) -> BlindSpot:
    """This exam sits in a context where the model misses more."""
    params = ev.ledger.parameters
    phrase, what = P.context_phrase(r.parameter, r.value, params), PLURAL.get(r.finding_type, "cancers")
    k, rest_k = int(r.k), round(r.rest_rate * r.rest_n)
    return BlindSpot(
        model_id=r.model_id, finding_type=what, context=phrase, sensitivity=r.rate, baseline=r.rest_rate, n=r.n,
        line=W.fit(f"{name} {found_words(r, params)}.", f"{name} misses more {what} here."),
        why=W.rows((phrase[0].upper() + phrase[1:], "Marked " + W.tally(k, r.n, what)),
                   ("Otherwise", "Marked " + W.tally(rest_k, r.rest_n, what)),
                   ("So on this exam", f"No mark from {name} is weaker reassurance than usual.")),
        group=result_group(r),
        text=f"{name} finds {pct(r.rate)} of {what} {phrase} ({k} of {r.n}), "
             f"against {pct(r.rest_rate)} otherwise. No mark from it is not reassuring.")


def _relevant_misses(ev: Evaluator, model_id: str, on_exam: pd.DataFrame) -> list[SubgroupResult]:
    """Finding types a silent model tends to miss that bear on another model's mark on this exam:
    the types that model named, or every weak type when the other mark carries no type."""
    theirs = on_exam[on_exam.model_id != model_id]
    if (on_exam.model_id == model_id).any() or theirs.empty:
        return []
    named, untyped = set(theirs.finding_type) - {"unknown"}, bool((theirs.finding_type == "unknown").any())
    return [r for r in _weak_types(ev, model_id) if untyped or r.value in named]


def _type_spot(ev: Evaluator, spec: ModelSpec, types: list[SubgroupResult]) -> BlindSpot:
    """A silent model tends to miss the kind of finding another model marked here."""
    name, kinds = spec.label, _join([PLURAL.get(r.value, r.value) for r in types])
    verb, every = W.misses(types[0].rate), ev.sensitivity(spec.model_id)
    line = (W.fit(f"{name} misses more {kinds} than other cancers.", f"{name} misses some {kinds}.")
            if verb.endswith("more") else W.fit(f"{name} {verb} {kinds}.", f"{name} often misses {kinds}."))
    pairs = [(PLURAL.get(r.value, r.value).capitalize(), "Marked " + W.tally(int(r.k), r.n)) for r in types]
    pairs.append(("All cancers", "Marked " + W.tally(round(every.value * every.n), every.n)))
    if not spec.reports_finding_type:
        pairs.append(("Finding type", f"From the report and pathology. {name} names none."))
    pairs.append(("So on this exam", f"No {marks_noun(spec)[:-1]} from {name} does not rule these out."))
    listed = " and ".join(f"{pct(r.rate)} of {PLURAL.get(r.value, r.value)} ({int(r.k)} of {r.n})" for r in types)
    return BlindSpot(model_id=spec.model_id, finding_type=", ".join(r.value for r in types), context="any breast",
                     sensitivity=types[0].rate, baseline=types[0].rest_rate, n=sum(r.n for r in types),
                     line=W.fit(line, f"{name} often misses some finding types."), why=W.rows(*pairs),
                     group={"finding_type": [r.value for r in types]},
                     text=f"{name} made no mark, but it finds only {listed}. Its silence does not rule those out.")


def _published_spots(ev: Evaluator, model_id: str, attrs: dict, profile: Optional[ModelProfile]) -> list[BlindSpot]:
    """Published misses that fit this exam and cannot be tested locally yet: one line per context."""
    name, out = label(model_id), {}
    for s in (profile.priors if profile else []):
        if not (s.metric == "sensitivity" and warns(s) and s.status == "untested" and fits(s, attrs)):
            continue
        key, value = next(t.split("=", 1) for t in s.targets if str(attrs.get(t.split("=")[0])) == t.split("=", 1)[1])
        phrase = P.context_phrase(key, value, ev.ledger.parameters, short=True)
        line = W.fit(f"{name}: studies report more misses {phrase}.", f"{name}: studies report more misses here.")
        spot = out.setdefault(line, BlindSpot(
            model_id=model_id, finding_type=type_label(s.finding_type) or "cancers", context=s.value or "",
            sensitivity=0.0, baseline=0.0, n=0, line=line, text=f"{name}: {s.text}{UNTESTED}",
            source=EvidenceSource.LITERATURE))
        spot.why.append(WhyRow(label="Published", text=s.text))
    for spot in out.values():
        spot.why.append(WhyRow(label="Here", text="Too few local cases to test this yet."))
    return list(out.values())


def blind_spots(ev: Evaluator, exam_id: str, attrs: dict, profiles: dict[str, ModelProfile]) -> list[BlindSpot]:
    """Where no mark from a model is weak reassurance on this exam. Kept short on purpose: one line
    for this exam's context, and the finding types a silent model tends to miss only when another
    model's mark makes them matter here. The model's full list lives in its profile."""
    out: list[BlindSpot] = []
    ai, marks = ev.ledger.world.ai_exams, ev.ledger.marks
    on_exam = marks[marks.exam_id == exam_id]
    for model_id in ai.loc[ai.exam_id == exam_id, "model_id"]:
        weak = [r for r in ev.scan(model_id) if r.metric == "sensitivity" and r.verdict == "weakness"]
        here = [r for r in weak if r.parameter not in ("finding_type", "density") and str(attrs.get(r.parameter)) == r.value]
        if here:
            out.append(_context_spot(ev, label(model_id), max(here, key=lambda x: x.rest_rate - x.rate)))
        types = _relevant_misses(ev, model_id, on_exam)
        if types:
            out.append(_type_spot(ev, get_model(model_id), types))
        out += _published_spots(ev, model_id, attrs, profiles.get(model_id))
    return out


# ---------------------------------------------------------------- one exam: the brief

def brief_for_exam(ev: Evaluator, exam_id: str, profiles: Optional[dict[str, ModelProfile]] = None) -> ExamBrief:
    profiles = profiles or {}
    L = ev.ledger
    marks = L.marks[L.marks.exam_id == exam_id]
    attrs = L.context(exam_id).attributes
    cards = [score_mark(ev, m, profiles.get(m["model_id"])) for m in marks.to_dict("records")]
    cards.sort(key=lambda c: -c.trust_score)
    spots = blind_spots(ev, exam_id, attrs, profiles)

    n_hi = sum(c.trust_level == TrustLevel.HIGH for c in cards)
    n_lo = sum(c.trust_level == TrustLevel.LOW for c in cards)
    n_mid = len(cards) - n_hi - n_lo
    if not cards:
        summary = "No AI marks on this exam."
    else:
        parts = [f"{n} {text}" for n, text in [(n_hi, "worth a close look"), (n_mid, "with a mixed record"),
                                               (n_lo, "low yield")] if n]
        summary = f"{len(cards)} AI mark{'s' if len(cards) != 1 else ''}: " + ", ".join(parts) + "."

    ran = list(L.world.ai_exams.loc[L.world.ai_exams.exam_id == exam_id, "model_id"])
    adjudication = []
    both = marks[marks.agreement == "both"]
    for (lat, view), _ in both.groupby(["laterality", "view"]):
        adjudication.append(f"{_both(len(ran) - 1)} flag the same area on {lat} {view}.")
    silent = [m for m in ran if m not in set(marks.model_id)]
    if silent and len(cards):
        adjudication.append(f"{' and '.join(label(m) for m in silent)} made no mark on this exam.")

    nudge = None
    top = next((c for c in cards if c.trust_score >= NUDGE_T and c.evidence), None)   # cards are sorted, best first
    if top:
        nudge = (f"{_both(len(ran) - 1)} flag the same spot here." if top.agreement == "both"
                 else f"{label(top.model_id)} left a mark with a strong record.")
    return ExamBrief(exam_id=exam_id, as_of=L.as_of.date(), summary=summary, cards=cards, blind_spots=spots,
                     adjudication=adjudication, nudge=nudge)
