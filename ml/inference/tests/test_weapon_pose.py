"""Tests de la lógica de inferencia armas + pose."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from ml.inference.weapon_pose import (
    Person, Point, Risk, WeaponDetection, adjusted_confidence, assess, distance_to_box,
    extract_people, extract_weapons, hand_tolerance, is_held, risk_level,
)


def fake_boxes(rows):
    """Imita Boxes/OBB de Ultralytics: arrays paralelos xyxy, conf y cls."""
    rows = np.asarray(rows, dtype=float).reshape(-1, 6)
    return SimpleNamespace(xyxy=rows[:, :4], conf=rows[:, 4], cls=rows[:, 5])


class ExtractWeaponsTest(unittest.TestCase):
    def test_reads_regular_boxes(self):
        result = SimpleNamespace(boxes=fake_boxes([[10, 20, 30, 40, 0.9, 0]]), obb=None)

        self.assertEqual(extract_weapons(result), [WeaponDetection(10, 20, 30, 40, 0.9, 0)])

    def test_reads_oriented_boxes_when_regular_boxes_are_missing(self):
        result = SimpleNamespace(boxes=None, obb=fake_boxes([[1, 2, 3, 4, 0.5, 1]]))

        self.assertEqual(extract_weapons(result), [WeaponDetection(1, 2, 3, 4, 0.5, 1)])

    def test_returns_every_detection_in_order(self):
        result = SimpleNamespace(
            boxes=fake_boxes([[0, 0, 5, 5, 0.8, 0], [6, 6, 9, 9, 0.4, 1]]), obb=None
        )

        self.assertEqual(
            extract_weapons(result),
            [WeaponDetection(0, 0, 5, 5, 0.8, 0), WeaponDetection(6, 6, 9, 9, 0.4, 1)],
        )

    def test_returns_empty_list_when_nothing_detected(self):
        self.assertEqual(extract_weapons(SimpleNamespace(boxes=fake_boxes([]), obb=None)), [])
        self.assertEqual(extract_weapons(SimpleNamespace(boxes=None, obb=None)), [])


def fake_pose(people, person_boxes=None):
    """Imita el resultado de pose: keypoints.data con forma (personas, 17, 3).

    ``people`` es una lista de diccionarios {índice_keypoint: (x, y, conf)};
    los puntos no indicados quedan en (0, 0) con confianza 0, como hace YOLO.
    ``person_boxes`` es opcional: una caja (x1, y1, x2, y2) por persona.
    """
    data = np.zeros((len(people), 17, 3))
    for p, kpts in enumerate(people):
        for idx, values in kpts.items():
            data[p, idx] = values
    boxes = None
    if person_boxes is not None:
        boxes = SimpleNamespace(xyxy=np.asarray(person_boxes, dtype=float).reshape(-1, 4))
    return SimpleNamespace(keypoints=SimpleNamespace(data=data), boxes=boxes)


LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6
LEFT_WRIST, RIGHT_WRIST = 9, 10


class ExtractPeopleTest(unittest.TestCase):
    def test_reads_both_wrists_when_visible(self):
        result = fake_pose([{LEFT_WRIST: (100, 200, 0.9), RIGHT_WRIST: (300, 210, 0.8)}])

        self.assertEqual(
            extract_people(result),
            [Person(left_wrist=Point(100, 200), right_wrist=Point(300, 210))],
        )

    def test_discards_low_confidence_wrist(self):
        result = fake_pose([{LEFT_WRIST: (100, 200, 0.9), RIGHT_WRIST: (0, 0, 0.1)}])

        self.assertEqual(
            extract_people(result), [Person(left_wrist=Point(100, 200), right_wrist=None)]
        )

    def test_wrist_exactly_at_threshold_counts_as_visible(self):
        result = fake_pose([{LEFT_WRIST: (10, 20, 0.5)}])

        self.assertEqual(extract_people(result, min_conf=0.5)[0].left_wrist, Point(10, 20))

    def test_threshold_is_configurable(self):
        result = fake_pose([{LEFT_WRIST: (10, 20, 0.6)}])

        self.assertIsNone(extract_people(result, min_conf=0.7)[0].left_wrist)

    def test_returns_every_person_in_order(self):
        result = fake_pose([{LEFT_WRIST: (1, 1, 0.9)}, {RIGHT_WRIST: (2, 2, 0.9)}])

        self.assertEqual(
            extract_people(result),
            [
                Person(left_wrist=Point(1, 1), right_wrist=None),
                Person(left_wrist=None, right_wrist=Point(2, 2)),
            ],
        )

    def test_returns_empty_list_without_people(self):
        self.assertEqual(extract_people(fake_pose([])), [])
        self.assertEqual(extract_people(SimpleNamespace(keypoints=None)), [])

    def test_wrists_lists_only_visible_ones(self):
        self.assertEqual(Person(Point(1, 2), None).wrists(), [Point(1, 2)])
        self.assertEqual(Person(None, None).wrists(), [])

    def test_reads_shoulders_and_person_height(self):
        result = fake_pose(
            [{LEFT_SHOULDER: (200, 100, 0.9), RIGHT_SHOULDER: (100, 100, 0.8)}],
            person_boxes=[[50, 40, 250, 440]],
        )

        person = extract_people(result)[0]

        self.assertEqual(person.left_shoulder, Point(200, 100))
        self.assertEqual(person.right_shoulder, Point(100, 100))
        self.assertEqual(person.height, 400)

    def test_height_is_none_without_person_boxes(self):
        self.assertIsNone(extract_people(fake_pose([{}]))[0].height)


class HandToleranceTest(unittest.TestCase):
    def test_uses_half_the_shoulder_width(self):
        person = Person(None, None, left_shoulder=Point(200, 0), right_shoulder=Point(100, 0))

        self.assertAlmostEqual(hand_tolerance(person), 50)

    def test_falls_back_to_person_height_when_a_shoulder_is_missing(self):
        person = Person(None, None, left_shoulder=Point(200, 0), right_shoulder=None, height=400)

        self.assertAlmostEqual(hand_tolerance(person), 40)

    def test_uses_the_larger_estimate_when_seen_in_profile(self):
        # De perfil los hombros casi se superponen: el ancho no sirve, manda la altura.
        person = Person(
            None, None, left_shoulder=Point(105, 0), right_shoulder=Point(100, 0), height=400
        )

        self.assertAlmostEqual(hand_tolerance(person), 40)

    def test_farther_person_gets_smaller_tolerance(self):
        near = Person(None, None, Point(300, 0), Point(100, 0), height=800)
        far = Person(None, None, Point(140, 0), Point(100, 0), height=160)

        self.assertLess(hand_tolerance(far), hand_tolerance(near))

    def test_returns_none_without_any_reference(self):
        self.assertIsNone(hand_tolerance(Person(None, None)))


# Caja de arma de 100x100 a 200x200 usada en los tests de distancia.
BOX = WeaponDetection(100, 100, 200, 200, 0.9, 0)


class DistanceToBoxTest(unittest.TestCase):
    def test_point_inside_is_zero(self):
        self.assertEqual(distance_to_box(Point(150, 150), BOX), 0)

    def test_point_on_the_edge_is_zero(self):
        self.assertEqual(distance_to_box(Point(200, 150), BOX), 0)

    def test_point_to_the_right_uses_horizontal_gap(self):
        self.assertEqual(distance_to_box(Point(230, 150), BOX), 30)

    def test_point_above_uses_vertical_gap(self):
        self.assertEqual(distance_to_box(Point(150, 60), BOX), 40)

    def test_point_in_diagonal_uses_both_gaps(self):
        # 30 a la derecha y 40 abajo de la esquina (200, 200): triángulo 3-4-5.
        self.assertAlmostEqual(distance_to_box(Point(230, 240), BOX), 50)


def person_with(left_wrist=None, right_wrist=None, height=400):
    """Persona de 400 px de alto: tolerancia de 40 px (10 % del alto)."""
    return Person(left_wrist, right_wrist, height=height)


class IsHeldTest(unittest.TestCase):
    def test_wrist_inside_the_box_is_held(self):
        self.assertTrue(is_held(BOX, person_with(left_wrist=Point(150, 150))))

    def test_wrist_within_tolerance_is_held(self):
        self.assertTrue(is_held(BOX, person_with(right_wrist=Point(230, 150))))

    def test_wrist_exactly_at_tolerance_is_held(self):
        self.assertTrue(is_held(BOX, person_with(right_wrist=Point(240, 150))))

    def test_wrist_beyond_tolerance_is_not_held(self):
        self.assertFalse(is_held(BOX, person_with(right_wrist=Point(241, 150))))

    def test_one_close_wrist_is_enough(self):
        person = person_with(left_wrist=Point(900, 900), right_wrist=Point(150, 150))

        self.assertTrue(is_held(BOX, person))

    def test_person_without_visible_wrists_is_not_held(self):
        self.assertFalse(is_held(BOX, person_with()))

    def test_without_tolerance_reference_only_a_wrist_inside_counts(self):
        self.assertTrue(is_held(BOX, person_with(left_wrist=Point(150, 150), height=None)))
        self.assertFalse(is_held(BOX, person_with(left_wrist=Point(205, 150), height=None)))


class AdjustedConfidenceTest(unittest.TestCase):
    def test_held_weapon_gets_a_boost(self):
        self.assertAlmostEqual(adjusted_confidence(0.5, held=True), 0.65)

    def test_boost_never_exceeds_one(self):
        self.assertEqual(adjusted_confidence(0.9, held=True), 1.0)

    def test_weapon_not_held_gets_a_penalty(self):
        self.assertAlmostEqual(adjusted_confidence(0.5, held=False), 0.2)


class RiskLevelTest(unittest.TestCase):
    def test_high_needs_confidence_above_threshold_and_held(self):
        self.assertEqual(risk_level(0.66, held=True), Risk.HIGH)

    def test_exactly_at_high_threshold_is_medium(self):
        self.assertEqual(risk_level(0.65, held=True), Risk.MEDIUM)

    def test_high_confidence_without_hand_is_not_high(self):
        self.assertEqual(risk_level(0.9, held=False), Risk.LOW)

    def test_exactly_at_medium_threshold_is_medium(self):
        self.assertEqual(risk_level(0.40, held=False), Risk.MEDIUM)

    def test_below_medium_threshold_is_low(self):
        self.assertEqual(risk_level(0.39, held=True), Risk.LOW)


class AssessTest(unittest.TestCase):
    def test_weapon_in_a_hand_is_high_risk(self):
        weapon = WeaponDetection(100, 100, 200, 200, 0.6, 0)
        people = [person_with(left_wrist=Point(900, 900)), person_with(left_wrist=Point(150, 150))]

        result = assess(weapon, people)

        self.assertTrue(result.held)
        self.assertAlmostEqual(result.confidence, 0.78)
        self.assertEqual(result.risk, Risk.HIGH)
        self.assertEqual(result.weapon, weapon)

    def test_weapon_without_people_is_low_risk(self):
        result = assess(WeaponDetection(100, 100, 200, 200, 0.9, 0), [])

        self.assertFalse(result.held)
        self.assertAlmostEqual(result.confidence, 0.36)
        self.assertEqual(result.risk, Risk.LOW)


if __name__ == "__main__":
    unittest.main()
