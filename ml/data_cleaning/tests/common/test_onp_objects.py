"""Tests for the closed list of non-dangerous objects (PROC-01 "Definición de clases y etiquetado")."""

from __future__ import annotations

import unittest

from ml.data_cleaning.common.onp_objects import (
    COCO, DETECTORS, ONP_OBJECTS, SAM3, YOLOE, object_for_query, objects_for_detector,
    onp_object,
)

# PROC-01 table: object, confused with, pre-annotation detector; billete appended (S2 of
# odd/tasks/sohas-dataset.md) so the earlier objects keep their order and category ids.
PROC01_TABLE = (
    ("celular", "arma_corta", COCO), ("billetera", "arma_corta", YOLOE),
    ("llaves", "arma_corta", YOLOE), ("botella", "arma_corta", COCO),
    ("control_remoto", "arma_corta", COCO), ("linterna", "arma_corta", YOLOE),
    ("tarjeta", "arma_corta", YOLOE), ("secador", "arma_corta", COCO),
    ("taladro", "arma_corta", YOLOE), ("paraguas", "arma_larga", COCO),
    ("escoba", "arma_larga", YOLOE), ("baston", "arma_larga", YOLOE),
    ("tripode", "arma_larga", YOLOE), ("billete", "arma_corta", YOLOE),
)


class OnpObjectsTest(unittest.TestCase):
    def test_list_follows_proc01_table(self):
        self.assertEqual([(o.key, o.confused_with, o.detector) for o in ONP_OBJECTS],
                         list(PROC01_TABLE))

    def test_coco_objects_use_coco_class_names(self):
        self.assertEqual({o.key: o.query for o in objects_for_detector(COCO)},
                         {"celular": "cell phone", "botella": "bottle", "control_remoto": "remote",
                          "secador": "hair drier", "paraguas": "umbrella"})

    def test_yoloe_objects_have_text_prompts(self):
        objects = objects_for_detector(YOLOE)
        self.assertEqual(len(objects), 9)
        for obj in objects:
            with self.subTest(key=obj.key):
                self.assertTrue(obj.query.strip())

    def test_keys_and_queries_are_unique(self):
        self.assertEqual(len({o.key for o in ONP_OBJECTS}), len(ONP_OBJECTS))
        self.assertEqual(len({(o.detector, o.query) for o in ONP_OBJECTS}), len(ONP_OBJECTS))

    def test_lookup_by_key(self):
        self.assertEqual(onp_object("taladro").query, "power drill")
        with self.assertRaises(ValueError) as ctx:
            onp_object("pistola")
        self.assertIn("not a non-dangerous object: 'pistola'", str(ctx.exception))

    def test_lookup_by_detector_query(self):
        self.assertEqual(object_for_query(COCO, "cell phone").key, "celular")
        self.assertEqual(object_for_query(YOLOE, "broom").key, "escoba")
        self.assertEqual(object_for_query(YOLOE, "banknote").key, "billete")
        for detector, query in ((COCO, "person"), (YOLOE, "cell phone"), ("sam3", "broom")):
            with self.subTest(detector=detector, query=query), self.assertRaises(ValueError):
                object_for_query(detector, query)

    def test_unknown_detector(self):
        with self.assertRaises(ValueError):
            objects_for_detector("sam3")

    def test_sam3_is_a_config_fallback_not_a_catalog_detector(self):
        self.assertEqual(SAM3, "sam3")
        self.assertEqual(DETECTORS, (COCO, YOLOE))
        self.assertNotIn(SAM3, {o.detector for o in ONP_OBJECTS})


if __name__ == "__main__":
    unittest.main()
