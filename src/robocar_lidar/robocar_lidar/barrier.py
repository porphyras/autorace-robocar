"""Шлагбаум по лидару: пока видна табличка на конце стрелы, проезд закрыт."""

from dataclasses import dataclass
import math

import numpy as np

CLOSED = 'closed'


@dataclass(frozen=True)
class BarrierConfig:
    """Параметры поиска таблички."""

    # True — положение стрелы берём только с лидара, по табличке на её конце (ширина 0.05 м).
    # Камера тут ошибается: стрела коричневая, а любое красное выше горизонта она принимает
    # за поднятую стрелу.
    flag_lidar: bool = False
    # Где искать табличку: дальность вперёд от оси колёс и отступ вбок от курса, м.
    flag_range: tuple = (0.15, 1.45)
    flag_half_width: float = 0.17
    # Табличка узкая: не шире flag_width м, но точек на ней не меньше flag_points.
    flag_width: float = 0.10
    flag_points: int = 3
    # От ближней кромки стоп-линии до таблички, м.
    line_to_flag: float = 0.36
    # Передний край робота от оси колёс, м.
    front_x: float = 0.066
    # Табличке верим, если flag_scans сканов показали её в одном месте трассы.
    # flag_tolerance — допустимый разброс, м.
    flag_scans: int = 3
    flag_tolerance: float = 0.08
    # Станция может начаться по одной табличке, без стоп-линии. Для этого робот должен
    # проехать flag_travel м, пока видит её на одном месте.
    flag_travel: float = 0.12
    # Сколько сканов подряд перед роботом должно быть пусто, чтобы считать стрелу поднятой.
    flag_open_scans: int = 8


def find_flag(points, cfg):
    """Найти табличку опущенной стрелы: (вперёд, влево) от оси колёс или None."""
    if points is None or len(points) == 0:
        return None
    pts = np.asarray(points, dtype=float)
    # Берём чуть шире полосы поиска. Иначе от стены или человека останется только край,
    # и он сойдёт за узкий предмет.
    pts = pts[(pts[:, 0] >= cfg.flag_range[0]) & (pts[:, 0] <= cfg.flag_range[1] + 0.1)
              & (np.abs(pts[:, 1]) <= cfg.flag_half_width + 2 * cfg.flag_width)]
    if len(pts) == 0:
        return None
    pts = pts[np.argsort(np.arctan2(pts[:, 1], pts[:, 0]))]
    gaps = np.hypot(*np.diff(pts, axis=0).T) > 0.07
    found = []
    for group in np.split(pts, np.flatnonzero(gaps) + 1):
        x, y = group.mean(axis=0)
        if len(group) >= cfg.flag_points and np.hypot(*np.ptp(group, axis=0)) <= cfg.flag_width \
                and abs(y) <= cfg.flag_half_width and x <= cfg.flag_range[1]:
            found.append((float(x), float(y)))
    return min(found) if found else None


class FlagTracker:
    """Следит за табличкой от скана к скану: стоит на месте или пропала."""

    def look_scan(self, obs):
        """Обновить положение стрелы по новому скану."""
        cfg = self.cfg
        if obs.scan_xy is None or obs.scan_stamp == self.scan_stamp:
            return
        self.scan_stamp = obs.scan_stamp
        lag = 0.0 if obs.scan_stamp is None else max(0.0, obs.now - obs.scan_stamp)
        here = obs.path - lag * max(0.0, obs.speed)
        flag = find_flag(obs.scan_xy, cfg)
        if flag is not None and self.at_gate and self.flag_path is not None \
                and abs(flag[1] - self.flag_side) > 0.08:
            flag = None  # табличка была не там, это столбик шлагбаума рядом с ней
        self.boom = None
        if flag is not None:
            place = here + flag[0] - cfg.front_x
            self.flag_marks = [m for m in self.flag_marks if here - m[0] <= 1.0][-29:] \
                + [(here, place, flag[1], obs.yaw)]
            same = [m for m in self.flag_marks if abs(m[1] - place) <= cfg.flag_tolerance]
            moved = self.at_gate and self.flag_path is not None \
                and abs(place - self.flag_path) > 2 * cfg.flag_tolerance
            if len(same) >= cfg.flag_scans and not moved:
                self.boom, self.closed_seen = CLOSED, True
                # У линии место таблички вбок больше не меняем: когда стрела поднимается, табличка
                # уходит к столбику, и иначе мы стали бы следить за ним.
                if not self.at_gate or self.flag_path is None:
                    self.flag_side = flag[1]
                self.flag_path = float(np.median([m[1] for m in same]))
                turn = [math.atan2(math.sin(m[3] - obs.yaw), math.cos(m[3] - obs.yaw))
                        for m in same]
                self.flag_ready = same[-1][0] - same[0][0] >= cfg.flag_travel \
                    and max(turn) - min(turn) <= 2 * cfg.confirm_max_turn \
                    and self.flag_path - here <= cfg.line_to_flag + cfg.start_distance
                self.boom_marks = [m for m in self.boom_marks if here - m[0] <= 1.0][-6:] \
                    + [(here, self.flag_path - cfg.line_to_flag)]
        self.flag_ready = self.flag_ready and self.boom == CLOSED
        # Стрела поднята, если робот стоит у линии, а впереди пусто до места таблички и чуть
        # дальше. Если что-то стоит ближе, оно может закрывать табличку, и робот ждёт.
        self.opened = 0 if not self.waiting or self.flag_path is None \
            or self.blocked(obs.scan_xy, self.flag_path - here + cfg.front_x) \
            else self.opened + 1

    def blocked(self, points, ahead):
        """Есть ли что-то перед роботом до места таблички (ahead м от оси колёс)."""
        cfg = self.cfg
        pts = np.asarray(points, dtype=float).reshape(-1, 2)
        # Смотрим прямо перед роботом и туда, где была табличка. Шире нельзя: если робот встал
        # правее середины, рядом окажется столбик шлагбаума, и ожидание не закончится.
        side = (np.abs(pts[:, 1]) <= 0.10) | (np.abs(pts[:, 1] - self.flag_side) <= 0.05)
        return int(((pts[:, 0] >= cfg.front_x) & side
                    & (pts[:, 0] <= ahead + 2 * cfg.flag_tolerance)).sum()) >= 2
