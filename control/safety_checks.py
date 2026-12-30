
class SafetyChecks:

    ALLOWED_COMMANDS = {
        "NEUTRAL",
        "UP", "DOWN", "LEFT", "RIGHT",
        "UP_LEFT", "UP_RIGHT",
        "DOWN_LEFT", "DOWN_RIGHT",
        "TOWARD_CAMERA", "AWAY_FROM_CAMERA",
        "STOP", "NO_COMMAND",
        "CONFIRM", "CHANGE_VIEW",
        "SELECT", "ADJUST"
    }

    def validate(self, command_data):

        command = command_data.get("command")

        if command not in self.ALLOWED_COMMANDS:
            return {
                "state": "STOPPED",
                "command": "STOP"
            }

        if command == "STOP":
            state = "STOPPED"

        elif command == "NEUTRAL":
            state = "NEUTRAL"

        elif command == "NO_COMMAND":
            state = "INACTIVE"

        elif command in {"CONFIRM", "CHANGE_VIEW", "SELECT", "ADJUST"}:
            state = "INTERFACE"

        else:
            state = "MOVING"

        validated = dict(command_data)
        validated["state"] = state

        return validated
