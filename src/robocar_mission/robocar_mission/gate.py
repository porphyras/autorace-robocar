"""Станция «Шлагбаум»: подъехать к линии, дождаться подъёма стрелы и проехать."""

from dataclasses import dataclass
import math

from robocar_lidar.barrier import BarrierConfig, FlagTracker
from robocar_mission.mission import Station
from robocar_perception.stop_line import CLOSED, LineTracker, OPEN, StopLineConfig

SEEK = 'seek'
APPROACH = 'approach'
WAIT = 'wait'
PASS = 'pass'


@dataclass(frozen=True)
class GateConfig(StopLineConfig, BarrierConfig):
    """Настройки станции; про линию — в StopLineConfig, про табличку — в BarrierConfig."""

    # Станция начинается, когда стоп-линия ближе start_distance м или видна опущенная
    # стрела. Таких кадров подряд должно быть start_frames.
    start_distance: float = 0.8
    start_frames: int = 2
    # Скорость подъезда к линии, м/с.
    approach_speed: float = 0.08
    # Сколько оставлять от переднего края робота до линии, м.
    stop_gap: float = 0.17
    # Сколько кадров подряд надо видеть поднятую стрелу, чтобы ехать.
    open_frames: int = 5
    # Сколько проехать за линию, чтобы закончить станцию, м.
    pass_distance: float = 0.8
    # Стоим у линии, а опущенной стрелы так и не видели. Значит, линия не та, или стрелу
    # не разглядеть, или её уже подняли. Через blind_wait с едем дальше.
    blind_wait: float = 6.0
    # Поднятую стрелу можно не увидеть, например из-за света от окна. Поэтому едем и тогда,
    # когда опущенной стрелы не видно clear_wait с подряд и её никто не загораживает.
    clear_wait: float = 4.0
    # Если у линии стрелы не оказалось, сколько ещё метров искать шлагбаум.
    rearm_path: float = 3.0

    def validate(self):
        positive = (self.camera_height, self.camera_hfov, self.line_half_width,
                    self.line_max_thickness, self.line_max_distance, self.line_angle_step,
                    self.boom_max_bearing, self.raised_min_elevation, self.raised_max_bearing,
                    self.boom_min_width, self.boom_max_height, self.confirm_tolerance,
                    self.start_distance, self.approach_speed, self.stop_gap,
                    self.pass_distance, self.line_to_boom, self.blind_wait, self.rearm_path,
                    self.clear_wait,
                    self.line_boom_tolerance, self.confirm_max_turn)
        if not all(math.isfinite(v) and v > 0 for v in positive):
            raise ValueError('геометрия, скорость и дистанции шлагбаума должны быть > 0')
        if not 0 < self.line_min_fraction <= 1 or not 0 <= self.confirm_share <= 1 \
                or not 0 <= self.edge_sharpness <= 1 or not 0 <= self.hidden_share <= 1 \
                or not 0 <= self.clear_share < 1:
            raise ValueError('доли line_min_fraction, confirm_share, edge_sharpness, '
                             'hidden_share, clear_share вне [0, 1]')
        if not 0 <= self.line_min_thickness < self.line_max_thickness:
            raise ValueError('нужно 0 <= line_min_thickness < line_max_thickness')
        if not 0 <= self.line_max_angle < 1.0:
            raise ValueError('line_max_angle вне [0, 1) рад')
        if len(self.line_margin) != 2 or not 0 < self.line_margin[0] < self.line_margin[1]:
            raise ValueError('line_margin — пара 0 < ближняя < дальняя')
        if not 0 <= self.boom_bottom < self.camera_height:
            raise ValueError('boom_bottom должен быть ниже камеры')
        if not self.stop_gap < self.start_distance <= self.line_max_distance:
            raise ValueError('нужно stop_gap < start_distance <= line_max_distance')
        if len(self.red_hue) % 2 or not all(0 <= h <= 179 for h in self.red_hue):
            raise ValueError('red_hue задаётся парами в 0..179')
        if min(self.start_frames, self.open_frames, self.confirm_frames) < 1 \
                or self.confirm_travel < 0 or min(self.tall_rows, self.tall_spread) < 0 \
                or self.boom_min_blob < 0:
            raise ValueError('число кадров должно быть не меньше 1, путь и строки — не меньше 0')
        if not 0 <= self.open_pixels < self.closed_pixels:
            raise ValueError('нужно 0 <= open_pixels < closed_pixels')
        if len(self.flag_range) != 2 or not 0 <= self.flag_range[0] < self.flag_range[1] \
                or min(self.flag_half_width, self.flag_width, self.line_to_flag,
                       self.flag_tolerance) <= 0 or self.flag_travel < 0 \
                or min(self.flag_points, self.flag_scans, self.flag_open_scans) < 1:
            raise ValueError('flag_range — пара 0 <= ближняя < дальняя, размеры таблички > 0')


class GateStation(LineTracker, FlagTracker, Station):
    """Останавливает робота у стоп-линии и пропускает, когда стрела поднята."""

    name = 'GATE'
    Config = GateConfig

    def __init__(self, cfg):
        self.cfg = cfg
        self.phase = None
        self.grid = None
        self.grid_shape = None
        self.stamp = None
        # Последние кадры: путь робота, где на пути видели линии и какой был курс.
        self.marks = []
        # Линия, которой верим, и линия, у которой стрелы не оказалось.
        self.confirmed = None
        self.ignored = None
        # На каком пути передний край робота дойдёт до линии.
        self.line_path = None
        self.boom = None
        self.clear = False
        # В каких столбцах кадра последний раз видели опущенную стрелу.
        self.boom_cols = None
        # Где должна быть линия, если судить по стреле: (путь робота, место линии).
        self.boom_marks = []
        self.seen = 0
        self.opened = 0
        self.closed_seen = False
        # Сколько пикселей опущенной стрелы видели самое большее, с какого момента её не видно
        # и сколько это уже длится, с.
        self.closed_down = 0
        self.clear_since = None
        self.clear_time = 0.0
        self.wait_since = None
        self.seek_from = None
        self.note = ''
        # Время последнего скана, в котором искали табличку.
        self.scan_stamp = None
        # Где видели табличку: путь робота, её место на пути, сдвиг влево и курс.
        self.flag_marks = []
        # Место опущенной таблички на пути и вбок. flag_ready — по ней можно начинать.
        self.flag_path = None
        self.flag_side = 0.0
        self.flag_ready = False

    def look(self, obs):
        """Обработать новые скан и кадр, если они пришли."""
        if self.cfg.flag_lidar:
            self.look_scan(obs)
        self.look_image(obs)

    def look_image(self, obs):
        if obs.image is None or obs.image_stamp == self.stamp:
            return
        self.stamp = obs.image_stamp
        lines, boom, by_boom = self.measure(obs.image)
        lidar = self.cfg.flag_lidar
        if lidar:
            by_boom, self.clear = None, False
        else:
            self.boom = boom
        # Кадр снят чуть раньше, поэтому считаем, где робот был в тот момент.
        lag = 0.0 if obs.image_stamp is None else max(0.0, obs.now - obs.image_stamp)
        here = obs.path - lag * max(0.0, obs.speed)
        # Место линии по стреле помним только за последний метр пути.
        self.boom_marks = [m for m in self.boom_marks if here - m[0] <= 1.0][-7:]
        if by_boom is not None:
            self.boom_marks.append((here, here + by_boom))
        line = self.confirm(here, lines, obs.yaw)
        if line is not None:
            self.confirmed = line
        expected = self.boom_line()
        if self.confirmed is not None and expected is not None \
                and abs(self.confirmed - expected) > self.cfg.line_boom_tolerance:
            self.confirmed = None  # стрела говорит, что линия не там
        near = self.confirmed is not None \
            and 0.0 < self.confirmed - obs.path <= self.cfg.start_distance
        closed = self.flag_ready if lidar else self.boom == CLOSED
        self.seen = self.seen + 1 if near or closed else 0
        # Поднятой стреле верим только у линии. Дальше красное над горизонтом может быть
        # человеком, а опущенную стрелу оттуда ещё не видно.
        at_line = near or self.phase in (WAIT, PASS)
        if not lidar:
            self.opened = self.opened + 1 if self.boom == OPEN and at_line else 0
        if self.boom == CLOSED:
            self.closed_seen = True
        if not self.clear:
            self.clear_since = None
        elif self.clear_since is None:
            self.clear_since = obs.now
        self.clear_time = 0.0 if self.clear_since is None else obs.now - self.clear_since
        if self.phase in (None, SEEK, APPROACH):
            if self.confirmed is not None:
                self.line_path = self.confirmed
            elif expected is not None:
                self.line_path = expected  # линии ещё нет, судим по стреле

    @property
    def waiting(self):
        return self.phase == WAIT

    @property
    def at_gate(self):
        return self.phase in (WAIT, PASS)

    def should_start(self, obs):
        self.look(obs)
        if self.seen < self.cfg.start_frames:
            return False
        self.closed_seen = self.boom == CLOSED or self.flag_path is not None
        return True

    def lane(self, obs, speed):
        if obs.lane_linear <= 0.0:
            return 0.0, obs.lane_angular  # полоса потеряна: стоим или ищем
        return min(obs.lane_linear, speed), obs.lane_angular

    def rearm(self, obs):
        """Стрелы у линии не оказалось: забыть линию и искать шлагбаум дальше."""
        self.ignored = self.line_path
        self.confirmed = self.line_path = None
        self.marks = []
        self.seen = 0
        self.phase = SEEK
        self.seek_from = obs.path

    def step(self, obs):
        self.look(obs)
        cfg = self.cfg
        if self.phase is None:
            self.phase = APPROACH
        if self.phase == SEEK:
            if self.seen >= cfg.start_frames:
                self.phase = APPROACH
                self.closed_seen = self.boom == CLOSED or self.flag_path is not None
            elif obs.path - self.seek_from > cfg.rearm_path:
                return None
        if self.phase == APPROACH:
            # Стрела уже поднята, проезжаем без остановки.
            if self.confirmed is not None and self.opened >= cfg.open_frames:
                self.phase = PASS
            elif self.line_path is not None and obs.path >= self.line_path - cfg.stop_gap:
                self.phase = WAIT
                self.wait_since = obs.now
        elif self.phase == WAIT:
            expected = self.boom_line()
            if self.opened >= (cfg.flag_open_scans if cfg.flag_lidar else cfg.open_frames) \
                    or self.closed_seen and self.clear_time >= cfg.clear_wait:
                self.phase = PASS
            elif expected is not None \
                    and obs.path < expected - cfg.stop_gap - cfg.line_boom_tolerance:
                # Встали не у той линии, стрела ещё далеко. Подъезжаем ближе.
                self.phase = APPROACH
                self.line_path = self.confirmed = None
            elif not self.closed_seen and obs.now - self.wait_since >= cfg.blind_wait:
                self.rearm(obs)
        elif self.phase == PASS and self.boom == CLOSED:
            self.phase = WAIT  # стрелу опустили снова
            self.wait_since = obs.now
        line = '' if self.confirmed is None else f', линия на {self.confirmed:.2f}'
        self.note = f'{self.phase}, стрела {self.boom}{line}'
        if self.phase == SEEK:
            return self.lane(obs, obs.lane_linear)
        if self.phase == APPROACH:
            return self.lane(obs, cfg.approach_speed)
        if self.phase == WAIT:
            return 0.0, 0.0
        if self.line_path is None:
            self.line_path = obs.path  # линию так и не увидели: отсчёт отсюда
        if obs.path >= self.line_path + cfg.pass_distance:
            return None
        return self.lane(obs, obs.lane_linear)
