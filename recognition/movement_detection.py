
class MovementDetector:

    def __init__(self, threshold=0.01, history_size=6):

        self.threshold = threshold
        self.history_size = history_size
        self.positions = []

    def detect_movement(self, landmarks):

        wrist = landmarks[0]

        current_position = {
            "x": wrist["x"],
            "y": wrist["y"],
            "z": wrist["z"]
        }

        # Store recent wrist positions
        self.positions.append(current_position)

        if len(self.positions) > self.history_size:
            self.positions.pop(0)

        if len(self.positions) < self.history_size:
            return "STATIONARY"

        # Divide measurements into older and newer groups
        midpoint = self.history_size // 2

        older = self.positions[:midpoint]
        newer = self.positions[midpoint:]

        # Calculate average positions
        old_average = {
            axis: sum(p[axis] for p in older) / len(older)
            for axis in ("x", "y", "z")
        }

        new_average = {
            axis: sum(p[axis] for p in newer) / len(newer)
            for axis in ("x", "y", "z")
        }

        # Calculate displacement
        dx = new_average["x"] - old_average["x"]
        dy = new_average["y"] - old_average["y"]
        dz = new_average["z"] - old_average["z"]

        # Detect horizontal movement
        horizontal = ""

        if dx > self.threshold:
            horizontal = "RIGHT"
        elif dx < -self.threshold:
            horizontal = "LEFT"

        # Detect vertical movement
        vertical = ""

        if dy > self.threshold:
            vertical = "DOWN"
        elif dy < -self.threshold:
            vertical = "UP"

        # Support diagonal movement
        if horizontal and vertical:
            return f"{vertical}_{horizontal}"

        if horizontal:
            return horizontal

        if vertical:
            return vertical

        # Detect depth movement
        if dz > self.threshold:
            return "AWAY_FROM_CAMERA"

        if dz < -self.threshold:
            return "TOWARD_CAMERA"

        return "STATIONARY"
