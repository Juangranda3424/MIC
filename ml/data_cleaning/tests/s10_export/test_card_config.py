"""Card config: strict validation, TODO detection, shipped configs load."""

from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path

from ml.data_cleaning.s10_export.domain.card_config import CardConfig

from .helpers import CARD

CONFIG_DIR = Path(__file__).resolve().parents[2] / "s10_export" / "config"


class CardConfigTest(unittest.TestCase):
    def test_valid_config(self):
        config = CardConfig.from_dict(copy.deepcopy(CARD))
        self.assertEqual(config.sources[0].license, "CC BY-NC 3.0")
        self.assertIsNone(config.consent)
        self.assertFalse(config.anonymized)
        self.assertEqual(config.known_limitations, ("Single subject.",))

    def test_unknown_key(self):
        data = copy.deepcopy(CARD)
        data["licence"] = "x"
        with self.assertRaisesRegex(ValueError, "unknown key.*licence"):
            CardConfig.from_dict(data)

    def test_unknown_source_key(self):
        data = copy.deepcopy(CARD)
        data["sources"][0]["year"] = 2020
        with self.assertRaisesRegex(ValueError, r"sources\[0\].*unknown key"):
            CardConfig.from_dict(data)

    def test_missing_key(self):
        data = copy.deepcopy(CARD)
        del data["contact"]
        with self.assertRaisesRegex(ValueError, "missing key.*contact"):
            CardConfig.from_dict(data)

    def test_wrong_types(self):
        cases = {"anonymized": "false", "title": 3, "known_limitations": "one",
                 "sources": [], "consent": 1, "authors": ""}
        for key, value in cases.items():
            data = copy.deepcopy(CARD)
            data[key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                CardConfig.from_dict(data)

    def test_todo_fields(self):
        data = copy.deepcopy(CARD)
        data["sources"][0]["notes"] = "TODO: check"
        data["known_limitations"] = ["ok", "TODO more"]
        self.assertEqual(CardConfig.from_dict(data).todo_fields(),
                         ["sources[0].notes", "authors", "contact", "known_limitations[1]"])

    def test_shipped_configs_are_valid(self):
        for name in ("uclm_card.json", "own_recordings_card.json"):
            with self.subTest(name=name):
                data = json.loads((CONFIG_DIR / name).read_text(encoding="utf-8"))
                config = CardConfig.from_dict(data)
                self.assertFalse(config.anonymized)
                self.assertIn("authors", config.todo_fields())
                self.assertIn("contact", config.todo_fields())

    def test_uclm_card_states_license(self):
        data = json.loads((CONFIG_DIR / "uclm_card.json").read_text(encoding="utf-8"))
        config = CardConfig.from_dict(data)
        self.assertEqual(config.sources[0].license, "CC BY-NC 3.0")
        self.assertIn("Mendeley Data", config.sources[0].url_or_reference)


if __name__ == "__main__":
    unittest.main()
