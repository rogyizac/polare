import pandas as pd

from polare.agent.curation import curate, extract_pathology, extract_report, extract_report_llm
from polare.contracts import Parameter, ParameterSource
from polare.data import parameters as P

REPORT = """SCREENING MAMMOGRAM, BILATERAL
CLINICAL HISTORY: 61-year-old woman for annual screening mammography. Mother diagnosed with breast cancer at age 54. No personal history of breast cancer.
COMPARISON: Screening mammogram dated 2025-01-04.
TECHNIQUE: Standard CC and MLO views of both breasts. Implant-displaced views were also obtained.
BREAST COMPOSITION: The breasts are heterogeneously dense, which may obscure small masses.
FINDINGS: Bilateral retropectoral silicone implants are present. Stable benign-appearing mass in the right breast, consistent with a fibroadenoma. There are fine pleomorphic calcifications in a grouped distribution in the left breast, upper outer quadrant, middle depth.
IMPRESSION: BI-RADS 0: Incomplete. Additional imaging evaluation is needed.
RECOMMENDATION: Diagnostic mammogram and possible ultrasound of the left breast."""


def test_report_extraction_reads_what_is_stated():
    s = extract_report("E1", REPORT)
    assert s.density.value == "C" and s.has_prior is True and s.implants is True
    assert s.family_history is True and s.personal_history is False and s.post_surgical is False
    assert s.assessment == 0
    assert [(f.finding_type.value, f.laterality.value, f.quadrant.value) for f in s.findings] == \
        [("calcification", "L", "upper outer")]          # the stable benign mass is not a finding


def test_report_extraction_handles_negation_and_baseline():
    text = REPORT.replace("Mother diagnosed with breast cancer at age 54.", "No known family history of breast or ovarian cancer.") \
                 .replace("Screening mammogram dated 2025-01-04.", "None. Baseline examination.")
    s = extract_report("E1", text)
    assert s.family_history is False and s.has_prior is False


def test_pathology_extraction_respects_negation():
    benign = "SPECIMEN: Left breast, upper inner quadrant, 4.5 cm from the nipple, ultrasound-guided core needle biopsy.\n" \
             "CLINICAL INFORMATION: 9 mm irregular mass on mammography.\n" \
             "FINAL DIAGNOSIS: Sclerosing adenosis. No atypia. No invasive carcinoma or ductal carcinoma in situ identified."
    p = extract_pathology(benign)
    assert p["malignant"] is False and p["path_laterality"] == "L" and p["path_finding_type"] == "mass"
    assert abs(p["path_depth"] - (1 - 4.5 / 12)) < 1e-6
    dcis = benign.replace("Sclerosing adenosis. No atypia. No invasive carcinoma or ductal carcinoma in situ identified.",
                          "Ductal carcinoma in situ, high nuclear grade. No invasive carcinoma identified.")
    assert extract_pathology(dcis)["malignant"] is True


def test_curation_recovers_the_answer_key_from_text_alone(world, ledger):
    truth = pd.DataFrame(world.sim_truth().values()).set_index("exam_id")
    m = ledger.exams[ledger.exams.status == "matured"].set_index("exam_id")
    t = truth.loc[m.index]
    assert (m.cancer.eq(True) == t.cancer).all()
    ca = m[m.cancer.eq(True)]
    assert (ca.ca_type == t.loc[ca.index, "finding_type"]).all()
    assert (ca.ca_laterality == t.loc[ca.index, "laterality"]).all()
    assert (ca.detection_mode == t.loc[ca.index, "detection_mode"]).all()
    reported = ledger.exams[ledger.exams.status != "unread"].set_index("exam_id")
    assert (reported.density == truth.loc[reported.index, "density"]).all()


def test_no_peeking(world, ledger):
    cutoff = ledger.as_of - pd.Timedelta(days=ledger.followup_days)
    assert ledger.marks.loc[ledger.marks.matured, "exam_date"].max() <= cutoff
    assert ledger.model_exams.exam_date.max() <= cutoff and ledger.cancers.exam_date.max() <= cutoff
    unread = ledger.exams[ledger.exams.status == "unread"]
    assert len(unread) and unread.assessment.isna().all()            # their own reports are not read
    earlier = curate(world, as_of="2025-06-30", parameters=P.CORE_PARAMETERS)
    assert earlier.exams.exam_date.max() <= pd.Timestamp("2025-06-30")
    assert earlier.pathology.collected.max() <= pd.Timestamp("2025-06-30")
    assert len(earlier.cancers) < len(ledger.cancers)


def test_unread_exams_carry_context_from_the_prior_report(ledger):
    unread = ledger.exams[(ledger.exams.status == "unread") & ledger.exams.context_from.notna()]
    ctx = ledger.context(unread.exam_id.iloc[0])
    assert ctx.provenance["density"].startswith("prior report") and ctx.attributes["density"] in "ABCD"
    assert ctx.provenance["age_band"] == "acquisition record"


def test_custom_parameter_from_codes_uses_only_earlier_codes(world):
    hs = Parameter(key="hs", label="Hidradenitis suppurativa", source=ParameterSource.ICD10, codes=["L73.2"])
    led = curate(world, parameters=P.CORE_PARAMETERS + [hs])
    coded = world.codes[world.codes.code == "L73.2"].groupby("patient_id").recorded.min()
    since = led.exams.patient_id.map(coded)
    assert ((led.exams.hs == "yes") == (since.notna() & (since <= led.exams.exam_date))).all()
    assert 0 < (led.exams.hs == "yes").mean() < 0.05


def test_report_phrase_parameter_ignores_negated_mentions():
    assert P.phrase_hit("A biopsy marker clip is present in the left breast.", ["biopsy marker"])
    assert not P.phrase_hit("No biopsy marker is seen.", ["biopsy marker"])


class FakeExtractor:
    """Mimics anthropic.Anthropic().messages.create returning one submit_report call."""

    def __init__(self):
        self.messages = self

    def create(self, **kw):
        from types import SimpleNamespace
        return SimpleNamespace(content=[SimpleNamespace(type="tool_use", id="t1", name="submit_report", input={
            "density": "D", "has_prior": True, "family_history": None, "personal_history": False, "implants": False,
            "post_surgical": False, "assessment": 1, "findings": []})])


def test_llm_extraction_and_fallback(monkeypatch):
    out = extract_report_llm("E1", REPORT, client=FakeExtractor(), provider="anthropic", model="fake")
    assert out.density.value == "D" and out.extracted_by == "anthropic:fake"
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert extract_report_llm("E1", REPORT).extracted_by == "rules"
