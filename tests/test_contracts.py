from polare.export_schemas import OUT, render


def test_schemas_in_sync_with_contracts():
    """contracts/*.schema.json must match contracts.py. Fix: make schemas, then commit."""
    for fname, text in render().items():
        assert (OUT / fname).exists(), f"missing contracts/{fname} — run `make schemas`"
        assert (OUT / fname).read_text() == text, f"contracts/{fname} is stale — run `make schemas`"
