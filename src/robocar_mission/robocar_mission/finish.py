"""Станция «Финиш»: доехать до клетчатой полосы и встать за ней."""

from dataclasses import dataclass
import math

from robocar_mission.mission import Station
from robocar_perception.finish_line import (checker_distance, checker_grid, FinishLineConfig,
                                            zone_fraction)


@dataclass(frozen=True)
class FinishConfig(FinishLineConfig):
    """Настройки станции; распознавание полосы и зоны — в FinishLineConfig."""

    checker_frames: int = 2
    # От ближнего края клетчатой полосы до её середины, то есть до линии финиша, м.
    line_offset: float = 0.036
    # На сколько ось колёс заезжает за линию финиша, м. Задний край корпуса в 0.213 м
    # позади оси.
    stop_beyond: float = 0.45
    zone_frames: int = 2
    # Сколько ещё проехать, когда увидели зону под камерой, м.
    stop_after: float = 0.35
    # Через сколько метров от начала станции искать зону и через сколько — клетки. Зону
    # раньше видно только сбоку. Клетки узнаются надёжнее, поэтому их ищем раньше,
    # с запасом на ошибку одометрии.
    min_path: float = 1.2
    checker_min_path: float = 0.8
    # Если ничего не увидели, встаём через max_path м от начала станции. Это ещё
    # до зоны торможения.
    max_path: float = 3.4

    def validate(self):
        bounds = (self.zone_lower, self.zone_upper)
        if any(len(b) != 3 for b in bounds) or not all(
                0 <= lo <= hi <= top for lo, hi, top in zip(*bounds, (179, 255, 255))):
            raise ValueError('zone_lower/zone_upper — HSV, H 0..179, S и V 0..255')
        if not 0 <= self.min_contrast <= 255:
            raise ValueError('min_contrast в 0..255')
        if not (0 <= self.roi_top < 1 and 0 <= self.roi_left < self.roi_right <= 1):
            raise ValueError('окно зоны вне кадра')
        if not 0 < self.zone_fraction <= 1 or min(self.zone_frames, self.checker_frames) < 1:
            raise ValueError('zone_fraction вне (0, 1] или число кадров < 1')
        if not 0 < self.checker_near < self.checker_far or self.checker_half_width <= 0:
            raise ValueError('нужно 0 < checker_near < checker_far, checker_half_width > 0')
        if not 0 < self.square_width[0] < self.square_width[1] \
                or not 0 < self.square_length[0] < self.square_length[1] \
                or not 0 <= self.white_fraction[0] < self.white_fraction[1] <= 1:
            raise ValueError('square_width, square_length и white_fraction — возрастающие пары')
        if self.checker_angles < 1 or self.min_transitions < 2 \
                or not 0 < self.min_anticorrelation <= 1:
            raise ValueError('checker_angles >= 1, min_transitions >= 2, '
                             'min_anticorrelation в (0, 1]')
        values = (self.min_path, self.checker_min_path, self.stop_after, self.max_path,
                  self.stop_beyond, self.line_offset, self.camera_height)
        if not all(math.isfinite(v) and v >= 0 for v in values) \
                or max(self.min_path, self.checker_min_path) >= self.max_path:
            raise ValueError('нужно 0 <= min_path, checker_min_path < max_path, расстояния >= 0')


class FinishStation(Station):
    """Последняя станция: едет по полосе и встаёт за линией финиша."""

    name = 'FINISH'
    Config = FinishConfig
    final = True

    def __init__(self, cfg):
        self.cfg = cfg
        self.start_path = None
        self.stop_path = None
        self.by_checker = False
        self.stamp = None
        self.grid = None
        self.grid_shape = None
        self.checker = 0
        self.zone = 0
        self.note = ''

    def should_start(self, obs):
        # Идёт сразу после шлагбаума, ждать нечего.
        if self.start_path is None:
            self.start_path = obs.path
        return True

    def look(self, obs, travelled):
        cfg = self.cfg
        if self.grid_shape != obs.image.shape[:2]:
            self.grid = checker_grid(obs.image.shape, cfg)
            self.grid_shape = obs.image.shape[:2]
        near = None
        if travelled >= cfg.checker_min_path:
            near = checker_distance(obs.image, cfg, self.grid)
        self.checker = self.checker + 1 if near is not None else 0
        if self.checker >= cfg.checker_frames:
            # Кадр снят чуть раньше, поправляем путь на эту задержку.
            lag = 0.0 if obs.image_stamp is None else max(0.0, obs.now - obs.image_stamp)
            line = obs.path - lag * max(0.0, obs.speed) + cfg.camera_x + near + cfg.line_offset
            stop = line + cfg.stop_beyond
            # Чем ближе полоса, тем точнее оценка. Но если она прыгнула далеко, это уже
            # не та полоса.
            if not self.by_checker:
                self.note = f'клетчатая полоса в {near:.2f} м от камеры через {travelled:.2f} м'
            if not self.by_checker or abs(stop - self.stop_path) < 0.15:
                self.stop_path = stop
                self.by_checker = True
        if self.stop_path is None and travelled >= cfg.min_path:
            seen = zone_fraction(obs.image, cfg) >= cfg.zone_fraction
            self.zone = self.zone + 1 if seen else 0
            if self.zone >= cfg.zone_frames:
                self.stop_path = obs.path + cfg.stop_after
                self.note = f'зона разгона через {travelled:.2f} м'

    def step(self, obs):
        cfg = self.cfg
        travelled = obs.path - self.start_path
        if obs.image is not None and obs.image_stamp != self.stamp:
            self.stamp = obs.image_stamp
            early = min(cfg.min_path, cfg.checker_min_path)
            if travelled >= early and (self.stop_path is None or self.by_checker):
                self.look(obs, travelled)
        if self.stop_path is None and travelled >= cfg.max_path:
            self.stop_path = obs.path
            self.note = f'ни полосы, ни зоны не увидел, стоп через {travelled:.2f} м'
        if self.stop_path is not None and obs.path >= self.stop_path:
            return None
        if obs.lane_linear <= 0.0:
            return 0.0, obs.lane_angular
        return obs.lane_linear, obs.lane_angular
