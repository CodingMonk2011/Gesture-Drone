
from recognition.geometry import calculate_distance


class CommandProcessor:

    def __init__(self):
        self.previous_gesture = None

    def reset(self):
        self.previous_gesture = None

    def process(self, gesture, movement, landmarks=None):

        # Detect when a gesture first appears
        new_gesture = gesture != self.previous_gesture
        self.previous_gesture = gesture

        # 1. Open palm: virtual movement
        if gesture == "OPEN_PALM":

            if movement == "STATIONARY":
                return {
                    "state": "NEUTRAL",
                    "command": "NEUTRAL"
                }

            return {
                "state": "MOVING",
                "command": movement
            }

        # 2. Fist: stop
        if gesture == "CLOSED_FIST":
            return {
                "state": "STOPPED",
                "command": "STOP"
            }

        # 3. Thumbs up: confirm selection
        if gesture == "THUMBS_UP" and new_gesture:
            return {
                "state": "INTERFACE",
                "command": "CONFIRM"
            }

        # 4. Victory: change camera
        if gesture == "VICTORY" and new_gesture:
            return {
                "state": "INTERFACE",
                "command": "CHANGE_VIEW"
            }

        # 5. Pointing: select dashboard element
        if gesture == "POINTING" and new_gesture and landmarks:

            return {
                "state": "INTERFACE",
                "command": "SELECT",
                "pointer_x": landmarks[8]["x"],
                "pointer_y": landmarks[8]["y"]
            }

        # 6. Pinch: adjust virtual setting
        if gesture == "PINCH" and landmarks:

            palm_size = calculate_distance(
                landmarks[0],
                landmarks[9]
            )

            pinch_distance = calculate_distance(
                landmarks[4],
                landmarks[8]
            )

            if palm_size > 0:
                value = pinch_distance / (palm_size * 0.30)
                value = max(0.0, min(1.0, value))

                return {
                    "state": "INTERFACE",
                    "command": "ADJUST",
                    "value": value
                }

        return {
            "state": "INACTIVE",
            "command": "NO_COMMAND"
        }
