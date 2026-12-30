
import unittest

from control.command_processor import CommandProcessor
from control.safety_checks import SafetyChecks


class TestCommandProcessor(unittest.TestCase):

    def setUp(self):
        self.processor = CommandProcessor()
        self.safety = SafetyChecks()

    def test_open_palm_right(self):

        result = self.processor.process(
            "OPEN_PALM",
            "RIGHT"
        )

        self.assertEqual(result["command"], "RIGHT")

    def test_diagonal_movement(self):

        result = self.processor.process(
            "OPEN_PALM",
            "UP_RIGHT"
        )

        self.assertEqual(result["command"], "UP_RIGHT")

    def test_neutral_movement(self):

        result = self.processor.process(
            "OPEN_PALM",
            "STATIONARY"
        )

        self.assertEqual(result["command"], "NEUTRAL")

    def test_closed_fist_stops(self):

        result = self.processor.process(
            "CLOSED_FIST",
            "RIGHT"
        )

        self.assertEqual(result["command"], "STOP")

    def test_thumbs_up_confirms_once(self):

        first = self.processor.process(
            "THUMBS_UP",
            "STATIONARY"
        )

        second = self.processor.process(
            "THUMBS_UP",
            "STATIONARY"
        )

        self.assertEqual(first["command"], "CONFIRM")
        self.assertEqual(second["command"], "NO_COMMAND")

    def test_victory_changes_view_once(self):

        first = self.processor.process(
            "VICTORY",
            "STATIONARY"
        )

        second = self.processor.process(
            "VICTORY",
            "STATIONARY"
        )

        self.assertEqual(first["command"], "CHANGE_VIEW")
        self.assertEqual(second["command"], "NO_COMMAND")

    def test_pointing_selects(self):

        landmarks = [
            {"x": 0.5, "y": 0.5, "z": 0.0}
            for _ in range(21)
        ]

        result = self.processor.process(
            "POINTING",
            "STATIONARY",
            landmarks
        )

        self.assertEqual(result["command"], "SELECT")

    def test_pinch_adjusts(self):

        landmarks = [
            {"x": 0.0, "y": 0.0, "z": 0.0}
            for _ in range(21)
        ]

        landmarks[9] = {"x": 0.0, "y": 1.0, "z": 0.0}
        landmarks[4] = {"x": 0.5, "y": 0.1, "z": 0.0}
        landmarks[8] = {"x": 0.55, "y": 0.1, "z": 0.0}

        result = self.processor.process(
            "PINCH",
            "STATIONARY",
            landmarks
        )

        self.assertEqual(result["command"], "ADJUST")
        self.assertGreaterEqual(result["value"], 0.0)
        self.assertLessEqual(result["value"], 1.0)

    def test_invalid_command_is_rejected(self):

        result = self.safety.validate({
            "state": "MOVING",
            "command": "INVALID_COMMAND"
        })

        self.assertEqual(result["command"], "STOP")


if __name__ == "__main__":
    unittest.main()
