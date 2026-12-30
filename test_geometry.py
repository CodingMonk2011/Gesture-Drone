
from recognition.geometry import get_landmark_distance

landmarks = [
    {"x": 0.0, "y": 0.0, "z": 0.0},
    {"x": 0.3, "y": 0.4, "z": 0.0},
    {"x": 0.5, "y": 0.5, "z": 0.0}
]

distance = get_landmark_distance(landmarks, 0, 1)

print("Distance:", distance)
