"""Скорость вдоль полосы: быстрее на прямой, медленнее в повороте и при большой ошибке."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class SpeedConfig:
    # Скорость на прямой, м/с.
    speed: float = 0.09
    # Скорость в повороте, м/с. Если она не меньше speed, замедления нет.
    turn_speed: float = 0.09
    # Пока ошибка меньше slow_error_start, едем на speed, после slow_error_full —
    # на turn_speed.
    slow_error_start: float = 0.06
    slow_error_full: float = 0.22
    # То же самое, но по тому, куда уходит полоса впереди, рад.
    slow_ahead_start: float = 0.10
    slow_ahead_full: float = 0.35
    # Разгоняемся не быстрее accel, м/с^2. Тормозим сразу.
    accel: float = 0.4
    # Сколько секунд ехать по последней команде, если полоса пропала.
    lost_hold: float = 0.0

    def validate(self):
        values = (self.speed, self.turn_speed, self.slow_error_start, self.slow_error_full,
                  self.slow_ahead_start, self.slow_ahead_full, self.accel, self.lost_hold)
        if not all(math.isfinite(v) and v >= 0 for v in values):
            raise ValueError('speed parameters must be finite and nonnegative')
        if self.speed > 0.40:
            raise ValueError('speed must be between 0 and 0.40 m/s')
        if not (self.slow_error_start < self.slow_error_full
                and self.slow_ahead_start < self.slow_ahead_full):
            raise ValueError('slow_*_start must be below slow_*_full')
        if self.accel <= 0:
            raise ValueError('accel must be positive')
        if self.lost_hold > 1.0:
            raise ValueError('lost_hold must not exceed 1 s')


def ramp(value, start, full):
    """0 до start, 1 после full, между ними линейно."""
    return min(1.0, max(0.0, (abs(value) - start) / (full - start)))


def target_speed(cfg, error, ahead):
    """Выбрать скорость по ошибке и по тому, куда полоса уходит впереди."""
    slow = min(cfg.turn_speed, cfg.speed)
    level = max(ramp(error, cfg.slow_error_start, cfg.slow_error_full),
                ramp(ahead, cfg.slow_ahead_start, cfg.slow_ahead_full))
    return cfg.speed - (cfg.speed - slow) * level


class SpeedPlanner:
    """Плавно разгоняет робота, тормозит сразу, а без полосы недолго едет по памяти."""

    def __init__(self, config):
        self.config = config
        self.reset()

    def reset(self):
        self.linear = 0.0
        self.angular = 0.0
        self.stamp = None
        self.seen = None

    def update(self, error, ahead, angular, stamp):
        """Полоса видна: посчитать скорость для этого кадра."""
        cfg = self.config
        goal = target_speed(cfg, error, ahead)
        dt = None if self.stamp is None else stamp - self.stamp
        if dt is None or not 0 < dt <= 0.5:
            # Первый кадр или долгая пауза: начинаем с малой скорости.
            self.linear = min(goal, min(cfg.turn_speed, cfg.speed))
        else:
            self.linear = min(goal, self.linear + cfg.accel * dt)
        self.angular = angular
        self.stamp = self.seen = stamp
        return self.linear

    def lost(self, stamp):
        """Полосы не видно: вернуть последнюю команду или None, если пора стоять."""
        cfg = self.config
        if self.seen is None or not 0 <= stamp - self.seen <= cfg.lost_hold:
            self.reset()
            return None
        self.linear = min(self.linear, cfg.turn_speed, cfg.speed)
        self.stamp = stamp
        return self.linear, self.angular
