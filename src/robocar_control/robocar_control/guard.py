"""Защита от наезда на ленты: поправляет поворот, чтобы колёса остались в полосе."""

from dataclasses import dataclass
import math

import cv2
import numpy as np
from robocar_perception.lane import projection

# Шаг сетки, до которой округляем точки лент на полу, м.
GRID = 0.01
# Сколько вариантов поворота пробуем.
STEPS = 41
# На сколько отрезков делим проверяемый путь.
SAMPLES = 12
# Ленту отличаем от буквы на дороге по форме. Дальше SHAPE_REACH м не смотрим.
SHAPE_REACH = 0.8
# Наименьшая длина ленты, м. Для белого, которое детектор не выбрал границей, она больше:
# белыми бывают и буквы.
MIN_LENGTH = 0.12
MIN_LENGTH_WHITE = 0.35


@dataclass(frozen=True)
class GuardConfig:
    # False — защита выключена, команда регулятора не меняется.
    guard: bool = False
    # Сколько места оставлять между колесом и лентой, м.
    guard_margin: float = 0.05
    # От середины робота до внешнего края колеса, м.
    guard_half_width: float = 0.108
    # Насколько камера впереди оси колёс, м.
    guard_camera_x: float = 0.06
    # На сколько метров вперёд от оси колёс проверяем путь.
    guard_reach: float = 0.30
    # Сколько секунд помнить ленту, которая ушла из кадра под бампер. 0 — не помнить.
    guard_memory: float = 2.0
    # Постоянная времени, с которой робот набирает заданный поворот, с. 0 — сразу.
    guard_lag: float = 0.0

    def validate(self):
        values = (self.guard_margin, self.guard_half_width, self.guard_camera_x,
                  self.guard_reach, self.guard_memory, self.guard_lag)
        if not all(math.isfinite(v) and v >= 0 for v in values):
            raise ValueError('guard parameters must be finite and nonnegative')
        if not (self.guard_margin <= 0.3 and 0.02 <= self.guard_half_width <= 0.5
                and self.guard_camera_x <= 0.5 and 0.1 <= self.guard_reach <= 1.0
                and self.guard_memory <= 10 and self.guard_lag <= 5):
            raise ValueError('guard parameters out of range')


def across(points):
    """Лежит ли полоса поперёк дороги, как стоп-линия или лежачий полицейский."""
    if len(points) < 8:
        return False
    values, vectors = np.linalg.eigh(np.cov(points.T))
    # Полоса вытянута поперёк курса (с точностью до 30 градусов) и тонкая.
    return (abs(vectors[1, 1]) >= 0.866
            and math.sqrt(max(values[0], 0.0)) <= max(0.02, 0.2 * math.sqrt(values[1])))


def tape_like(points, tape_width, length):
    """Похоже ли это на ленту: буквы и стрелки на дороге короче и толще."""
    if len(points) < 5:
        return False
    extent = math.hypot(*np.ptp(points, axis=0))
    return extent >= length and len(points) * GRID ** 2 <= 2.0 * tape_width * extent


def floor_points(mask, roi, cfg, right, guard, chain=(), sure=True):
    """Точки ленты на полу относительно робота: x вперёд от оси колёс, y влево."""
    # chain — пиксели границы, которую выбрал детектор. sure — цвету можно верить (жёлтый),
    # а белыми на дороге бывают ещё буквы и стрелки.
    # Граница рядом с роботом всегда уходит за край кадра: левая за левый, правая за правый.
    # Блики, стрелки и лента соседней полосы до своего края не достают, их пропускаем.
    top, bottom = roi
    height, width = mask.shape
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (mask[top:bottom] == 255).astype(np.uint8), connectivity=8)
    x0 = stats[:, cv2.CC_STAT_LEFT]
    side = x0 + stats[:, cv2.CC_STAT_WIDTH] == width if right else x0 == 0
    f = width / (2.0 * np.tan(cfg.camera_hfov / 2.0))
    c, s = np.cos(cfg.camera_pitch), np.sin(cfg.camera_pitch)
    chosen = {labels[int(y) - top, int(x)] for x, y in chain
              if top <= y < bottom and 0 <= x < width}
    found = [np.zeros((0, 2))]
    for label in range(1, count):
        if not side[label]:
            continue
        ys, xs = np.nonzero(labels == label)
        k = (ys + top - (height - 1) / 2) / f
        below = k * c + s > 1e-3
        forward = cfg.camera_height * (c - k * s) / np.where(below, k * c + s, 1.0)
        lateral = (xs - (width - 1) / 2) / f * (c * forward + s * cfg.camera_height)
        keep = below & (forward <= SHAPE_REACH)
        points = np.c_[forward[keep] + guard.guard_camera_x, -lateral[keep]]
        points = np.unique(np.rint(points / GRID), axis=0) * GRID
        length = MIN_LENGTH if sure or label in chosen else MIN_LENGTH_WHITE
        if not tape_like(points, cfg.tape_width_m, length):
            continue
        points = points[points[:, 0] <= guard.guard_camera_x + guard.guard_reach + 0.1]
        if len(points) and not across(points):
            found.append(points)
    return np.vstack(found)


def in_view(points, shape, roi, cfg, guard, border=12):
    """Какие точки пола видны камере сейчас; у края кадра в border пикселей — не в счёт."""
    height, width = shape
    x, y = points[:, 0] - guard.guard_camera_x, points[:, 1]
    radius = np.hypot(x, y)
    px, py = projection(width, height, radius, np.arctan2(-y, x), cfg)
    return ((x > 0.02) & (border <= px) & (px < width - border)
            & (roi[0] <= py) & (py < roi[1] - border))


def rollout(linear, command, rate, guard):
    """Куда приедет робот с такой командой поворота: точки пути (x, y, курс)."""
    # Робот поворачивает не сразу. Скорость поворота начинается с измеренной rate и догоняет
    # команду с постоянной времени guard_lag. Если guard_lag = 0, путь — дуга окружности.
    step = guard.guard_reach / SAMPLES
    dt = step / linear
    path = np.zeros((SAMPLES + 1, 3))
    x = y = heading = 0.0
    for i in range(1, SAMPLES + 1):
        if guard.guard_lag > 0:
            rate += (command - rate) * (1.0 - math.exp(-dt / guard.guard_lag))
        else:
            rate = command
        turn = rate * dt
        x += step * math.cos(heading + turn / 2)
        y += step * math.sin(heading + turn / 2)
        heading += turn
        path[i] = x, y, heading
    return path


def violation(points, left, path, guard):
    """Насколько путь задевает ленту и запас до неё (сумма по точкам, м)."""
    if not len(points):
        return 0.0
    dx = points[:, 0, None] - path[None, :, 0]
    dy = points[:, 1, None] - path[None, :, 1]
    nearest = np.argmin(dx * dx + dy * dy, axis=1)
    rows = np.arange(len(points))
    dx, dy, heading = dx[rows, nearest], dy[rows, nearest], path[nearest, 2]
    along = dx * np.cos(heading) + dy * np.sin(heading)
    # offset — насколько точка левее пути робота, м.
    offset = dy * np.cos(heading) - dx * np.sin(heading)
    need = guard.guard_half_width + guard.guard_margin
    # Ленту чуть дальше конца пути тоже учитываем: сразу остановиться робот не может.
    on_path = ((nearest > 0) | (along >= 0)) & ((nearest < len(path) - 1) | (along <= need))
    short = need - (offset if left else -offset)
    return float(np.clip(short[on_path], 0.0, 2 * need).sum())


class Guard:
    """Помнит ленты рядом с роботом и поправляет поворот, если он ведёт на ленту."""

    def __init__(self, config):
        self.config = config
        self.reset()

    def reset(self):
        # Точки лент относительно робота: x, y и время, когда их видели.
        self.left = np.zeros((0, 3))
        self.right = np.zeros((0, 3))

    def move(self, distance, turn):
        """Сдвинуть запомненные ленты: робот проехал distance м и повернул на turn рад."""
        if abs(distance) > 0.2 or abs(turn) > 0.6:
            # Одометрия прыгнула, и где теперь ленты, уже неизвестно.
            self.reset()
            return
        dx, dy = distance * math.cos(turn / 2), distance * math.sin(turn / 2)
        c, s = math.cos(turn), math.sin(turn)
        for points in (self.left, self.right):
            x, y = points[:, 0] - dx, points[:, 1] - dy
            points[:, 0], points[:, 1] = c * x + s * y, -s * x + c * y

    def observe(self, result, cfg, stamp):
        """Обновить ленты по кадру; из памяти берём только то, чего камера не видит."""
        guard = self.config
        masks = (result.yellow, result.white) if cfg.yellow_left else (result.white, result.yellow)
        # Границы, которые выбрал детектор. Если он видел только одну линию, вторая граница
        # не настоящая, а посчитанная, и её не берём.
        chains = ([p[:2] for p in result.pairs] if result.mode in ('pair', 'left') else [],
                  [p[2:] for p in result.pairs] if result.mode in ('pair', 'right') else [])
        fresh = []
        for old, mask, right in ((self.left, masks[0], False), (self.right, masks[1], True)):
            keep = (stamp - old[:, 2] <= guard.guard_memory) & (old[:, 0] > -0.05)
            if keep.any():
                keep &= ~in_view(old, mask.shape, result.roi, cfg, guard)
            seen = floor_points(mask, result.roi, cfg, right, guard, chains[right],
                                sure=right != cfg.yellow_left)
            points = np.vstack((np.c_[seen, np.full(len(seen), stamp)], old[keep]))
            # В каждой клетке сетки оставляем одну точку, свежая важнее старой.
            _, first = np.unique(np.rint(points[:, :2] / GRID), axis=0, return_index=True)
            fresh.append(points[np.sort(first)])
        self.left, self.right = fresh

    def steer(self, linear, angular, max_angular, rate=None):
        """Поворот поближе к angular, но без наезда на ленты: (поворот, изменён ли)."""
        # rate — измеренная скорость поворота, рад/с. None — считаем, что робот уже поворачивает
        # так, как велит команда.
        guard = self.config
        if linear < 0.02 or not (len(self.left) or len(self.right)):
            return angular, False

        def cost(command):
            path = rollout(linear, command, command if rate is None else rate, guard)
            return (violation(self.left, True, path, guard)
                    + violation(self.right, False, path, guard))

        if cost(angular) <= 0.0:
            return angular, False
        options = np.linspace(-max_angular, max_angular, STEPS)
        costs = [round(cost(option), 3) for option in options]
        # Лучший поворот меньше всего задевает ленты, а из равных — ближе к желаемому.
        best = min(range(STEPS), key=lambda i: (costs[i], abs(options[i] - angular)))
        return float(options[best]), True
