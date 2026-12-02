from polare.agent.evaluation import Evaluator, benjamini_hochberg, p_two_proportions, wilson
from polare.agent.profile import build_profile
from polare.contracts import EvidenceEntry, LiteraturePrior, Parameter, ParameterSource
from polare.data import parameters as P
from polare.pipeline import build


def test_wilson_bounds():
    lo, hi = wilson(5, 10)
    assert 0 < lo < 0.5 < hi < 1
    assert wilson(0, 0) == (0.0, 1.0)


def test_benjamini_hochberg():
    q = benjamini_hochberg([0.001, 0.01, 0.02, 0.8])
    assert q == sorted(q) and abs(q[0] - 0.004) < 1e-9 and q[-1] == 0.8
    assert p_two_proportions(50, 100, 50, 100) == 1.0


def test_only_matured_exams_are_evaluated(ev, ledger):
    assert ev.marks.matured.all()
    assert set(ev.model_exams.exam_id) <= set(ledger.exams.loc[ledger.exams.status == "matured", "exam_id"])


def test_rediscovers_model_a_false_calcification_marks_in_dense_breasts(ev):
    dense = ev.fp_per_exam("model_a", finding_type="calcification", density_group=P.DENSE)
    other = ev.fp_per_exam("model_a", finding_type="calcification", density_group=P.NON_DENSE)
    assert dense.value > 1.8 * other.value
    r = ev.result("model_a", "fp_per_exam", "calcification", "density_group", P.DENSE)
    assert r.verdict == "weakness" and r.q_value < 0.01


def test_rediscovers_model_a_scar_marks(ev):
    r = ev.result("model_a", "fp_per_exam", "architectural_distortion", "post_surgical", "yes")
    assert r.verdict == "weakness" and r.rate > 4 * r.rest_rate


def test_rediscovers_model_b_calcification_blind_spot(ev):
    calc = ev.sensitivity("model_b", finding_type="calcification")
    mass = ev.sensitivity("model_b", finding_type="mass")
    assert mass.value - calc.value > 0.2
    assert ev.sensitivity("model_a", finding_type="calcification").value - calc.value > 0.2


def test_rediscovers_model_b_implant_noise(ev):
    r = ev.result("model_b", "fp_per_exam", None, "implants", "yes")
    assert r.verdict == "weakness" and r.rate > 1.8 * r.rest_rate


def test_agreement_between_models_is_informative(ev):
    t = ev.agreement_table().set_index(["model_id", "agreement"]).precision
    assert t["model_a", "both"] > 4 * t["model_a", "only"]
    assert t["model_b", "both"] > 4 * t["model_b", "only"]


def test_version_change_is_visible_before_outcomes(pipe):
    ev = pipe.evaluator
    c1, e1 = ev.marks_per_exam("model_a", "a-1.1", "calcification")
    c2, e2 = ev.marks_per_exam("model_a", "a-1.2", "calcification")
    assert c2 / e2 < 0.75 * c1 / e1
    changes = pipe.profiles["model_a"].changes
    assert any(s.finding_type == "calcification" and s.value == "a-1.2" for s in changes)


def test_profile_reads_like_the_built_in_story(pipe):
    a, b = pipe.profiles["model_a"], pipe.profiles["model_b"]
    assert a.version == "a-1.2" and b.version == "b-0.9" and a.n_exams > b.n_exams > 0
    assert any(s.parameter == "density_group" and s.finding_type == "calcification" for s in a.weaknesses)
    assert any(s.parameter == "score_band" and "high" in s.value for s in a.strengths)
    assert any(s.parameter == "implants" for s in b.weaknesses)
    assert all(s.n and s.text for s in a.strengths + a.weaknesses + b.strengths + b.weaknesses)


def _kb(*priors: LiteraturePrior) -> list[EvidenceEntry]:
    return [EvidenceEntry(id=f"test{i}", topic="subgroup_performance", title="t", authors="A B", finding="f", priors=[p])
            for i, p in enumerate(priors)]


def test_published_priors_are_checked_against_local_results(ev):
    kb = _kb(
        LiteraturePrior(model_class="commercial_detection", metric="false_positive", direction="higher",
                        parameter="density", values=["C", "D"], finding_type="calcification", statement="more in dense"),
        LiteraturePrior(model_class="any_ai", metric="false_positive", direction="lower", parameter="post_surgical",
                        values=["yes"], finding_type="architectural_distortion", statement="fewer on scars"),
        LiteraturePrior(model_class="any_ai", metric="sensitivity", direction="lower", parameter="race_ethnicity",
                        values=["group x"], statement="not in the data model"),
        LiteraturePrior(model_class="open_source_classifier", metric="sensitivity", direction="lower",
                        parameter="implants", values=["yes"], statement="other class of model"),
    )
    by_text = {s.text: s for s in build_profile(ev, "model_a", kb).priors}
    assert by_text["more in dense"].status == "confirmed" and by_text["more in dense"].targets == [f"density_group={P.DENSE}"]
    assert by_text["fewer on scars"].status == "contradicted"
    assert by_text["not in the data model"].status == "untested" and by_text["not in the data model"].targets == []
    assert "other class of model" not in by_text


def test_adding_a_parameter_surfaces_a_hidden_weakness(world):
    hs = Parameter(key="hidradenitis_suppurativa", label="Hidradenitis suppurativa", source=ParameterSource.ICD10,
                   codes=["L73.2"])
    before = build(world=world, kb=[])
    after = build(world=world, parameters=P.CORE_PARAMETERS + [hs], kb=[])
    assert before.evaluator.result("model_a", "fp_per_exam", "mass", "hidradenitis_suppurativa", "yes") is None
    r = after.evaluator.result("model_a", "fp_per_exam", "mass", "hidradenitis_suppurativa", "yes")
    assert r.verdict == "weakness" and r.rate > 3 * r.rest_rate


def test_new_model_has_no_local_profile_yet(world):
    early = build(world=world, as_of="2025-05-01", kb=[])     # model_b went live in March 2025
    prof = early.profiles["model_b"]
    assert prof.n_exams == 0 and not prof.strengths and not prof.weaknesses
    assert "no exams with a known 12-month outcome" in prof.summary
    assert isinstance(early.evaluator, Evaluator)
