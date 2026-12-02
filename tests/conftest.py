import pytest

from polare.data.loaders import load_world
from polare.data.simulator import simulate, write
from polare.pipeline import build


@pytest.fixture(scope="session")
def world(tmp_path_factory):
    d = tmp_path_factory.mktemp("world")
    write(d, simulate(n_patients=4000, seed=11))
    return load_world(d)


@pytest.fixture(scope="session")
def pipe(world):
    return build(world=world, kb=[])


@pytest.fixture(scope="session")
def ledger(pipe):
    return pipe.ledger


@pytest.fixture(scope="session")
def ev(pipe):
    return pipe.evaluator
