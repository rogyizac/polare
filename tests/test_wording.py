"""Every message the radiologist reads first is one short line with no statistics; the counts sit behind it."""
import re

from polare.agent import wording as W
from polare.agent.assist import brief_for_exam

STATISTIC = re.compile(r"%|\d+ of \d|(?<![-\w.])\d+\.\d+")   # a percentage, a count or a rate (not a version)
FINDING_TYPE = re.compile(r"mass|calcification|asymmetr|distortion", re.I)


def _plain(line: str) -> bool:
    return 0 < len(line.split()) <= W.MAX_WORDS and not STATISTIC.search(line)


def _briefs(pipe, n=200):
    unread = pipe.ledger.exams.loc[pipe.ledger.exams.status == "unread", "exam_id"]
    return [brief_for_exam(pipe.evaluator, e, pipe.profiles) for e in unread.head(n)]


def test_scales_read_the_same_everywhere():
    assert W.frequency(0.004) == "almost never" and W.frequency(0.03) == "rarely" and W.frequency(0.61) == "usually"
    assert W.are_cancer(0.5) == "are cancer about half the time" and W.are_cancer(0.3) == "are often cancer"
    assert W.misses(0.41) == "often misses" and W.misses(0.51) == "misses about half of" and W.finds(0.96) == "finds nearly all"


def test_counts_become_natural_frequencies():
    assert W.one_in(6, 972) == "about 1 in 160" and W.one_in(147, 198) == "about 3 in 4"
    assert W.one_in(20, 39) == "about half" and W.one_in(108, 113) == "nearly all" and W.one_in(0, 71) == ""
    assert W.tally(6, 972, "were on a cancer") == "6 of 972 were on a cancer, about 1 in 160"
    assert W.tally(0, 71, "were on a cancer") == "0 of 71 were on a cancer"


def test_fit_keeps_a_line_under_ten_words():
    long = "This candidate sentence has far too many words to be shown first."
    assert W.fit(long, "Short enough.") == "Short enough." and W.fit("Short enough.", long) == "Short enough."


def test_every_line_in_the_reading_room_is_short_and_has_no_statistics(pipe):
    briefs = _briefs(pipe)
    cards = [c for b in briefs for c in b.cards]
    spots = [s for b in briefs for s in b.blind_spots]
    assert cards and all(_plain(c.line) for c in cards), [c.line for c in cards if not _plain(c.line)]
    assert all(_plain(s.line) for s in spots), [s.line for s in spots if not _plain(s.line)]
    assert all(_plain(text) for b in briefs for text in b.adjudication + ([b.nudge] if b.nudge else []))
    assert all("BI-RADS" not in c.line for c in cards)                       # decision support only


def test_the_counts_sit_behind_every_line(pipe):
    for b in _briefs(pipe, 80):
        for c in b.cards:
            assert c.why and re.search(r"\d+ of [\d,]+ were on a cancer", c.why[0].text), c.why
            assert c.why[-1].label == "Record" and "95% interval" in c.why[-1].text
        assert all(s.why for s in b.blind_spots)


def test_a_hot_spot_is_never_explained_with_a_finding_type(pipe):
    """Model B names no finding type, so nothing said about one of its hot spots may use one."""
    cards = [c for b in _briefs(pipe) for c in b.cards if c.model_id == "model_b"]
    assert cards
    for c in cards:
        own = [c.line, c.stratum] + [r.text for r in c.why if r.label in ("Hot spots like this", "Like this means")]
        assert not any(FINDING_TYPE.search(text) for text in own), own


def test_a_typed_mark_only_cites_a_reason_established_for_its_own_type(pipe):
    """Model A's false marks in dense breasts are calcification marks: a mass mark must not borrow that reason."""
    marks = pipe.ledger.marks.set_index(["exam_id", "model_id", "mark_id"]).finding_type
    words = {"mass": "mass", "calcification": "calcification", "asymmetry": "asymmetry",
             "architectural_distortion": "architectural distortion"}
    for b in _briefs(pipe):
        for c in (c for c in b.cards if c.model_id == "model_a" and c.line.startswith(("Many false", "Fewer false"))):
            own = words[marks[(b.exam_id, c.model_id, c.mark_id)]]
            assert f"false {own} marks" in c.line, (own, c.line)


def test_missed_finding_types_show_only_when_another_mark_makes_them_matter(pipe):
    marks = pipe.ledger.marks
    for b in _briefs(pipe):
        on_exam = marks[marks.exam_id == b.exam_id]
        for s in (s for s in b.blind_spots if s.context == "any breast"):
            theirs = on_exam[on_exam.model_id != s.model_id]
            assert not (on_exam.model_id == s.model_id).any() and len(theirs)          # that model was silent
            named = set(theirs.finding_type)
            assert "unknown" in named or set(s.finding_type.split(", ")) <= named      # and the type is in play


def test_profile_lines_are_short_and_carry_their_counts(pipe):
    for prof in pipe.profiles.values():
        local = prof.strengths + prof.weaknesses + prof.found_by_type + prof.changes
        assert local and all(_plain(s.line) and s.why for s in local), [s.line for s in local if not _plain(s.line)]


def test_untyped_model_keeps_finding_types_out_of_its_strengths_and_weaknesses(pipe):
    a, b = pipe.profiles["model_a"], pipe.profiles["model_b"]
    assert not a.found_by_type                                   # Model A names the type: it belongs in its profile
    assert not any(s.parameter == "finding_type" or s.finding_type for s in b.strengths + b.weaknesses)
    assert all(s.metric == "sensitivity" for s in b.found_by_type)
    assert all(any(r.label == "Finding type" for r in s.why) for s in b.found_by_type)
