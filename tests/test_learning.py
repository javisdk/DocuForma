import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "motor"))

from motor.aprendizaje_decision import fit_head
from motor import entrenar_mistral as training


def test_get_catalog_is_derived_from_training_samples_without_template(monkeypatch):
    monkeypatch.setattr(
        training,
        "load_dataset",
        lambda: {
            "samples": [
                {"label": "Equipo orbital alfa", "detail": "", "zone": "Laboratorio", "topic": "Óptica"},
                {"label": "Equipo orbital beta", "detail": "", "zone": "Laboratorio", "topic": "Óptica"},
            ]
        },
    )
    catalog = training.get_catalog()
    assert [entry["label"] for entry in catalog] == ["Equipo orbital alfa", "Equipo orbital beta"]


def test_fit_head_learns_arbitrary_new_classes_from_one_example_each():
    features = np.eye(4, dtype=np.float32)
    center, weights = fit_head(features, np.arange(4), 4)
    scores = (features - center) @ weights
    assert scores.argmax(axis=1).tolist() == [0, 1, 2, 3]
    assert center.shape == (4,)
    assert weights.shape == (4, 4)
