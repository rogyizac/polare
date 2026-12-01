from polare.data.simulator import simulate


def test_deterministic():
    a = simulate(200, seed=3)
    b = simulate(200, seed=3)
    assert [e.model_dump() for e in a[0]] == [e.model_dump() for e in b[0]]


def test_world_shapes(world):
    assert len(world.exams) == len(world.outcomes) == len(world.reads)
    assert len(world.ai_exams) == 3 * len(world.exams)
    assert 0.01 < world.outcomes.cancer_within_12mo.mean() < 0.04
    assert 0.06 < world.reads.recalled.mean() < 0.18
