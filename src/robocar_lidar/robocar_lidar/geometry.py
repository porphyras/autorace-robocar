"""Углы и повороты точек."""

import math

import numpy as np


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def clamp(value, limit):
    return max(-limit, min(limit, value))


def rotate(points, angle):
    c, s = math.cos(angle), math.sin(angle)
    points = np.asarray(points, dtype=float)
    return np.column_stack((c * points[:, 0] - s * points[:, 1],
                            s * points[:, 0] + c * points[:, 1]))
