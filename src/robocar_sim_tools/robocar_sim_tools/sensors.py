"""Помехи лидара, одометрии и гироскопа."""

import math

import numpy as np


def disturb_ranges(ranges, rng, sigma, dropout):
    """Добавить шум и выбросить часть точек. Пропавшая точка — inf, как у настоящего лидара."""
    out = np.array(ranges, dtype=np.float32)
    valid = np.isfinite(out)
    if sigma > 0:
        out[valid] += rng.normal(0.0, sigma, int(valid.sum())).astype(np.float32)
        out[valid] = np.maximum(out[valid], 0.0)
    if dropout > 0:
        out[rng.random(out.shape) < dropout] = np.inf
    return out


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


class OdomError:
    """Одометрия, которая ошибается в длине пути и постепенно уводит курс."""

    def __init__(self, scale=1.0, yaw_drift=0.0, yaw_per_meter=0.0):
        self.scale = scale
        self.yaw_drift = yaw_drift
        self.yaw_per_meter = yaw_per_meter
        self.last = None
        self.pose = None

    def rate(self, linear):
        """Насколько уходит курс за секунду при такой линейной скорости, рад/с."""
        return self.yaw_drift + self.yaw_per_meter * abs(linear) * self.scale

    def update(self, stamp, x, y, yaw):
        """Принять точную позу и вернуть испорченную (x, y, yaw)."""
        if self.last is None:
            self.last = (stamp, x, y, yaw)
            self.pose = (x, y, yaw)
            return self.pose
        t0, x0, y0, yaw0 = self.last
        dx, dy = x - x0, y - y0
        # Сдвиг за шаг в осях робота: вперёд и влево.
        forward = (math.cos(yaw0) * dx + math.sin(yaw0) * dy) * self.scale
        left = (-math.sin(yaw0) * dx + math.cos(yaw0) * dy) * self.scale
        turn = wrap(yaw - yaw0) + self.yaw_drift * max(0.0, stamp - t0) \
            + self.yaw_per_meter * math.hypot(forward, left)
        px, py, pyaw = self.pose
        self.pose = (px + math.cos(pyaw) * forward - math.sin(pyaw) * left,
                     py + math.sin(pyaw) * forward + math.cos(pyaw) * left,
                     wrap(pyaw + turn))
        self.last = (stamp, x, y, yaw)
        return self.pose
