import pytest

from polare.data.loaders import load_world
from polare.data.simulator import simulate, write
from polare.ledger.metrics import Ledger


@pytest.fixture(scope="session")
def world(tmp_path_factory):
    d = tmp_path_factory.mktemp("world")
    write(d, *simulate(n_patients=3000, seed=11))
    return load_world(d)


@pytest.fixture(scope="session")
def ledger(world):
    return Ledger(world, "2026-06-01", followup_days=365)
