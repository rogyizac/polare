"""Registry of the AI models Polare watches.

Both entries are placeholders: no real product or published model is attached yet.
To connect a real model, add a `ModelSpec` here and write an adapter that emits
`AIOutput` rows (see docs/architecture.md). Never attach simulated performance to a
real product name.
"""

from __future__ import annotations

from datetime import date

import pandas as pd

from polare.contracts import Localization, ModelKind, ModelSpec, ModelVersion

MODELS: list[ModelSpec] = [
    ModelSpec(
        model_id="model_a", label="Model A", kind=ModelKind.COMMERCIAL, localization=Localization.REGION,
        reports_finding_type=True, literature_class="commercial_detection",
        description="Commercial detection model (placeholder). Marks a region, gives it a score and names "
                    "the finding type: mass, calcification, asymmetry or architectural distortion.",
        versions=[ModelVersion(version="a-1.1", effective=date(2023, 1, 1)),
                  ModelVersion(version="a-1.2", effective=date(2025, 6, 1))],
    ),
    ModelSpec(
        model_id="model_b", label="Model B", kind=ModelKind.OPEN_SOURCE, localization=Localization.GRADCAM,
        reports_finding_type=False, literature_class="open_source_classifier",
        description="Open-source exam classifier (placeholder). Gives an exam-level score; regions come "
                    "from a Grad-CAM saliency map, so they are coarse and carry no finding type.",
        versions=[ModelVersion(version="b-0.9", effective=date(2025, 3, 1))],
    ),
]

_BY_ID = {m.model_id: m for m in MODELS}


def get_model(model_id: str) -> ModelSpec:
    return _BY_ID[model_id]


def label(model_id: str) -> str:
    return _BY_ID[model_id].label if model_id in _BY_ID else model_id


def version_on(spec: ModelSpec, when) -> str | None:
    """Version in service on a date, or None if the model was not deployed yet."""
    day = pd.Timestamp(when).date()
    current = None
    for v in spec.versions:
        if day >= v.effective:
            current = v.version
    return current


def other_models(model_id: str) -> list[ModelSpec]:
    return [m for m in MODELS if m.model_id != model_id]
