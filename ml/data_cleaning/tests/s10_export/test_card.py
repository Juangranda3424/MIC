"""Dataset card rendering: license, anonymization warning, TODOs, tables."""

from __future__ import annotations

import copy
import dataclasses
import unittest

from ml.data_cleaning.s10_export.domain.card import CardInputs, render_card
from ml.data_cleaning.s10_export.domain.card_config import CardConfig
from ml.data_cleaning.s10_export.domain.summary import count_index

from .helpers import CARD, LEAKAGE

CLASSES = ("arma_de_fuego", "cuchillo", "objeto_no_peligroso")


def inputs(**overrides) -> CardInputs:
    rows = [{"split": s, "label_state": "positive", "n_arma_de_fuego": "1", "n_cuchillo": "0",
             "n_objeto_no_peligroso": "0"} for s in ("train", "val", "test")]
    base = CardInputs(
        config=CardConfig.from_dict(copy.deepcopy(CARD)),
        version="v1", created_at="2026-10-20T00:00:00Z", git_commit="abc123",
        profile="uclm", classes=CLASSES, counts=count_index(rows, CLASSES),
        capture={"videos": 3, "missing_in_manifest": 0, "cameras": {"C1": 3},
                 "locations": {"P1": 3}, "subjects": {"V1": 3}, "resolutions": {"640x480": 3},
                 "fps": {"25": 3}},
        processing=[{"stage": "s08_materialize", "config": "s08_materialize/config/m.json",
                     "sha256": "f" * 64, "parameters": "near_duplicate_max_hamming 4"}],
        quality={"gate_summary": {"total": 2, "passed": 1, "warnings": 1, "blocking_failed": 0},
                 "gates": [{"id": "tiny_boxes", "severity": "warning", "status": "warn",
                            "detail": "53.5% tiny"},
                           {"id": "integrity", "severity": "blocking", "status": "pass",
                            "detail": "0 errors"}]},
        leakage=copy.deepcopy(LEAKAGE),
        reproduce=["python -m ml.data_cleaning.s10_export --dataset ds"],
    )
    return dataclasses.replace(base, **overrides)


class RenderCardTest(unittest.TestCase):
    def test_states_license_and_sources(self):
        card = render_card(inputs())
        self.assertTrue(card.startswith("# Test dataset (v1)\n"))
        self.assertIn("| Source A | https://example.org/a | CC BY-NC 3.0 | public |", card)

    def test_not_anonymized_warning(self):
        card = render_card(inputs())
        self.assertIn("NOT ANONYMIZED", card)
        self.assertIn("contain faces", card)
        self.assertIn("experiments only", card)

    def test_anonymized_drops_the_warning(self):
        config = dataclasses.replace(inputs().config, anonymized=True)
        card = render_card(inputs(config=config))
        self.assertNotIn("NOT ANONYMIZED", card)
        self.assertIn("Anonymized: yes", card)

    def test_todo_fields_are_listed(self):
        card = render_card(inputs())
        self.assertIn("TODO fields still open: `authors`, `contact`", card)

    def test_consent_null_and_text(self):
        self.assertIn("Not stated in this card", render_card(inputs()))
        config = dataclasses.replace(inputs().config, consent="Signed forms on file.")
        self.assertIn("Signed forms on file.", render_card(inputs(config=config)))

    def test_classes_and_counts_tables(self):
        card = render_card(inputs())
        self.assertIn("| 0 | `arma_de_fuego` |", card)
        self.assertIn("| 2 | `objeto_no_peligroso` |", card)
        self.assertIn("| train | 1 | 1 | 0 | 0 | 1 | 0 | 0 |", card)

    def test_capture_quality_leakage_and_processing(self):
        card = render_card(inputs())
        self.assertIn("C1: 3", card)
        self.assertIn("640x480: 3", card)
        self.assertIn("| tiny_boxes | warning | warn | 53.5% tiny |", card)
        self.assertIn("| group:subject_id | warn | V1 in all |", card)
        self.assertIn("ffffffffffff", card)
        self.assertIn("python -m ml.data_cleaning.s10_export --dataset ds", card)
        self.assertIn("abc123", card)

    def test_optional_sections_say_not_provided(self):
        card = render_card(inputs(capture=None, quality=None, git_commit=None))
        self.assertIn("No manifest given", card)
        self.assertIn("No metrics.json given", card)
        self.assertIn("unknown", card)

    def test_limitations_and_uses(self):
        card = render_card(inputs())
        self.assertIn("- Single subject.", card)
        self.assertIn("Research on weapon detection.", card)
        self.assertIn("Surveillance of real people.", card)


if __name__ == "__main__":
    unittest.main()
