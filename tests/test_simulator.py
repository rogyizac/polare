import pandas as pd

from polare.data import geometry as geo
from polare.data.images import HEIGHT, WIDTH, SyntheticImages
from polare.data.models import MODELS, get_model
from polare.data.simulator import simulate


def test_deterministic():
    a, b = simulate(150, seed=3), simulate(150, seed=3)
    assert [e.model_dump() for e in a.exams] == [e.model_dump() for e in b.exams]
    assert [r.text for r in a.reports] == [r.text for r in b.reports]


def test_world_shapes(world):
    truth = pd.DataFrame(world.sim_truth().values())
    assert len(world.exams) == len(world.reports) == len(truth)
    assert 0.012 < truth.cancer.mean() < 0.035
    assert set(world.codes.system) == {"icd10", "cpt"}
    assert world.pathology.accession.is_unique


def test_models_only_log_after_deployment(world):
    ai = world.ai_exams.merge(world.exams[["exam_id", "exam_date"]], on="exam_id")
    for spec in MODELS:
        first = pd.Timestamp(spec.versions[0].effective)
        assert ai.loc[ai.model_id == spec.model_id, "exam_date"].min() >= first
    assert not get_model("model_b").reports_finding_type
    assert set(world.marks.loc[world.marks.model_id == "model_b", "finding_type"]) == {"unknown"}


def test_every_mark_is_inside_breast_tissue(world):
    outside = [m for m in world.marks.itertuples() if not geo.inside_tissue(m.view, m.x, m.y)]
    assert not outside


def test_synthetic_image_matches_the_geometry(world):
    exam_id = world.exams.exam_id.iloc[0]
    provider = SyntheticImages(world.sim_truth())
    img = provider.view(exam_id, "L", "CC")
    assert img.shape == (HEIGHT, WIDTH) and img.dtype.name == "uint8"
    assert (img == provider.view(exam_id, "L", "CC")).all()          # deterministic
    assert img[:, -3:].max() == 0                                   # black beyond the skin line
    assert img[HEIGHT // 2, 20] > 0                                 # tissue at the chest wall
