
import math


def calculate_distance(point1, point2):
    dx = point1["x"] - point2["x"]
    dy = point1["y"] - point2["y"]
    dz = point1["z"] - point2["z"]

    return math.sqrt(dx**2 + dy**2 + dz**2)


def get_landmark_distance(landmarks, index1, index2):
    point1 = landmarks[index1]
    point2 = landmarks[index2]

    return calculate_distance(point1, point2)
