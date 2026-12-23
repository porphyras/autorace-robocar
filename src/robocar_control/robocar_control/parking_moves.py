"""Движения на парковке: где робот у ряда, проезд до точки, поворот на месте."""

from dataclasses import dataclass
import math

from robocar_lidar.geometry import clamp, wrap


@dataclass(frozen=True)
class ParkingMovesConfig:
    """Скорости, коэффициенты и допуски манёвра."""

    # На сколько ось колёс при стоянке глубже центра короба, м. Так корпус встаёт
    # по центру клетки.
    park_offset: float = 0.04
    # От центра короба до середины полосы, м. Туда робот выезжает из клетки.
    lane_depth: float = 0.81
    # Наибольшая и наименьшая скорость хода, м/с, и поворота, рад/с.
    drive_speed: float = 0.22
    min_speed: float = 0.03
    turn_rate: float = 1.2
    min_turn: float = 0.2
    # Коэффициенты: по расстоянию до цели, по курсу и по уходу вбок.
    k_distance: float = 1.5
    k_heading: float = 2.0
    k_lateral: float = 2.0
    # С какой ошибкой считаем, что доехали (м) и довернули (рад).
    position_tolerance: float = 0.01
    yaw_tolerance: float = 0.03


class ParkingMoves:
    """Считает место робота у ряда (x вдоль ряда, y вглубь клеток) и команды к цели."""

    def course(self, obs):
        """Курс по гироскопу: одометрия занижает развороты на месте."""
        if obs.gyro_yaw is None:
            return obs.yaw + self.shift
        self.shift = obs.gyro_yaw - obs.yaw
        return obs.gyro_yaw

    def pose(self, obs):
        """Обновить и вернуть место робота у ряда: x, y и курс."""
        yaw = wrap(self.course(obs) - self.row_yaw)
        if self.odom is not None:
            # Сколько проехали, берём из одометрии (назад — с минусом), а в какую сторону —
            # из уточнённого курса.
            dx, dy = obs.x - self.odom[0], obs.y - self.odom[1]
            ds = dx * math.cos(obs.yaw) + dy * math.sin(obs.yaw)
            mid = self.yaw + wrap(yaw - self.yaw) / 2
            self.x += ds * math.cos(mid)
            self.y += ds * math.sin(mid)
        self.yaw = yaw
        self.odom = (obs.x, obs.y)
        return self.x, self.y, self.yaw

    def targets(self):
        """Куда ехать: ось свободной клетки, глубина стоянки и середина полосы."""
        return (self.marker[0] + self.side * self.cfg.cell_pitch,
                self.marker[1] + self.cfg.park_offset,
                self.marker[1] - self.cfg.lane_depth)

    def drive(self, error, limit):
        """Скорость к цели: чем ближе, тем медленнее, но не меньше min_speed."""
        v = clamp(self.cfg.k_distance * error, limit)
        return math.copysign(max(abs(v), self.cfg.min_speed), v)

    def heading(self, yaw, target):
        return clamp(self.cfg.k_heading * wrap(target - yaw), self.cfg.turn_rate)

    def turn(self, yaw, target, next_phase):
        err = wrap(target - yaw)
        if abs(err) < self.cfg.yaw_tolerance:
            self.phase = next_phase
            return 0.0, 0.0
        w = clamp(self.cfg.k_heading * err, self.cfg.turn_rate)
        return 0.0, math.copysign(max(abs(w), self.cfg.min_turn), w)
