"""Write JSON Schemas for every contract into /contracts. Run: make schemas"""
import json
from pathlib import Path

from polare.contracts import ALL_MODELS, CONTRACT_VERSION

OUT = Path(__file__).resolve().parents[2] / "contracts"


def render() -> dict[str, str]:
    files = {}
    for name, model in ALL_MODELS.items():
        schema = model.model_json_schema()
        schema["$comment"] = f"Generated from src/polare/contracts.py (v{CONTRACT_VERSION}). Do not edit by hand."
        files[f"{name}.schema.json"] = json.dumps(schema, indent=2) + "\n"
    return files


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for fname, text in render().items():
        (OUT / fname).write_text(text)
        print(f"wrote contracts/{fname}")


if __name__ == "__main__":
    main()
