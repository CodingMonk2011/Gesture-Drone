
def extract_landmarks(hand_landmarks):
    """
    Extract all 21 hand landmarks from MediaPipe.

    Each landmark contains normalized x, y, and z coordinates.
    """

    landmarks = []

    for landmark in hand_landmarks:
        point = {
            "x": landmark.x,
            "y": landmark.y,
            "z": landmark.z
        }

        landmarks.append(point)

    return landmarks


def print_landmarks(landmarks):
    """
    Print the coordinates of all 21 landmarks.
    """

    for index, point in enumerate(landmarks):
        print(
            f"Landmark {index}: "
            f"X={point['x']:.3f}, "
            f"Y={point['y']:.3f}, "
            f"Z={point['z']:.3f}"
        )
