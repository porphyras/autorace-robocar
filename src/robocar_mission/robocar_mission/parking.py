"""Станция «Парковка»: найти свободную клетку, заехать, постоять и выехать."""

from dataclasses import dataclass
import math

import numpy as np
from robocar_control.parking_moves import ParkingMoves, ParkingMovesConfig
from robocar_lidar.geometry import clamp, rotate, wrap
from robocar_lidar.parking_cells import (cell_points, CellChecker, find_marker,
                                         ParkingCellsConfig)
from robocar_mission.mission import Station
from robocar_perception.parking_row import (gap_light, island_before, ParkingRowConfig,
                                            probe_blue, row_end, RowTracker)

# Фазы станции. TURN_BACK нужна, если клетка вблизи оказалась занята.
FIND = 'FIND'
APPROACH = 'APPROACH'
TURN_IN = 'TURN_IN'
TURN_BACK = 'TURN_BACK'
ENTER = 'ENTER'
HOLD = 'HOLD'
EXIT = 'EXIT'
TURN_OUT = 'TURN_OUT'


@dataclass(frozen=True)
class ParkingConfig(ParkingRowConfig, ParkingCellsConfig, ParkingMovesConfig):
    """Настройки станции: ряд ищет камера, предмет в клетке — лидар."""

    # Сколько кадров подряд нужно, чтобы начать станцию и чтобы выбрать клетку.
    start_frames: int = 3
    decide_frames: int = 3
    # Клетку выбираем, когда короб впереди не дальше decide_ahead м.
    decide_ahead: float = 0.8
    # Сколько стоять в клетке, с. По регламенту не меньше 2 с после полной остановки.
    hold_time: float = 2.5
    # Если скорость меньше, считаем, что робот стоит, м/с.
    still_speed: float = 0.005
    # Если за столько метров клетка не нашлась, едем дальше по полосе.
    give_up_path: float = 2.0
    # Если короба не видно, отсчитываем клетки от дальнего конца ряда, когда до него меньше
    # empty_decide м. Издалека конец виден грубо: в 0.9 м один пиксель — это 4 см, в 0.7 м —
    # 2.5 см. А ближе 0.6 м ряд уходит из кадра. 0 — без короба не парковаться.
    empty_decide: float = 0.0
    # Куда ехать, если обе клетки пустые: +1 — в дальнюю, -1 — в ближнюю.
    empty_side: int = 1

    def validate(self):
        positive = (self.camera_height, self.camera_hfov, self.edge_step, self.edge_angle,
                    self.marker_depth, self.marker_tolerance, self.cell_pitch, self.lane_depth,
                    self.probe_half, self.drive_speed, self.min_speed, self.turn_rate,
                    self.min_turn, self.k_distance, self.k_heading, self.position_tolerance,
                    self.yaw_tolerance, self.hold_time, self.still_speed, self.give_up_path)
        if not all(math.isfinite(v) and v > 0 for v in positive):
            raise ValueError('параметры парковки должны быть положительными')
        if not 0 < self.edge_near < self.edge_far:
            raise ValueError('edge_near < edge_far')
        pairs = (self.edge_left, self.edge_distance, self.probe_depth, self.gap_depth,
                 self.tape_depth, self.tape_hue, self.marker_size, self.floor_light)
        if not all(len(p) == 2 and p[0] < p[1] for p in pairs[:6]) \
                or len(pairs[6]) != 2 or len(pairs[7]) != 2:
            raise ValueError('диапазоны задаются парами (меньшее, большее)')
        if len(self.empty_range) != 2 or not 0 < self.empty_range[0] < self.empty_range[1] \
                or len(self.cell_depth) != 2 or not 0 <= self.cell_depth[0] < self.cell_depth[1] \
                or len(self.end_depth) != 2 or not 0 <= self.end_depth[0] < self.end_depth[1]:
            raise ValueError('empty_range, cell_depth и end_depth — пары (меньшее, большее)')
        if min(self.empty_decide, self.blue_value_ratio) < 0 \
                or self.empty_side not in (-1, 1) or min(self.end_gap, self.end_run) <= 0 \
                or not 0 <= self.cell_inset < self.cell_pitch / 2:
            raise ValueError('empty_decide и blue_value_ratio >= 0, empty_side +-1, '
                             'end_gap и end_run > 0, cell_inset меньше половины клетки')
        if self.step_white < 0 or len(self.step_left) != 2 \
                or not 0 < self.step_left[0] < self.step_left[1] or self.step_start <= 0:
            raise ValueError('step_white >= 0, step_left — пара (меньшее, большее)')
        if not 0 <= self.blue_no < self.blue_yes <= 1 or not 0 <= self.gap_light <= 1 \
                or not 0 <= self.gap_tape <= 1 or not 0 <= self.gap_blue <= 1:
            raise ValueError('нужно 0 <= blue_no < blue_yes <= 1, доли gap_* в [0, 1]')
        if min(self.blue_blur, self.blue_s_margin, self.blue_min_chroma) < 0:
            raise ValueError('blue_blur, blue_s_margin, blue_min_chroma не меньше 0')
        if min(self.floor_value_ratio, self.floor_chroma_ratio, self.blue_chroma_ratio) <= 0:
            raise ValueError('отношения светлого пола к асфальту должны быть > 0')
        if self.min_speed > self.drive_speed or self.drive_speed > 0.25:
            raise ValueError('скорость заезда в (min_speed, 0.25]: назад адаптер даёт до 0.25')
        counts = (self.marker_points, self.probe_min_samples, self.start_frames,
                  self.decide_frames)
        if self.edge_rows < 3 or min(counts) < 1:
            raise ValueError('слишком мало строк или точек')


def default_log(text):
    print(f'[parking] {text}', flush=True)


class Parking(RowTracker, CellChecker, ParkingMoves, Station):
    """Заезд передом в свободную клетку из двух, стоянка и выезд задом на полосу."""

    name = 'PARKING'
    Config = ParkingConfig

    def __init__(self, cfg, log=default_log):
        self.cfg = cfg
        self.log = log
        self.phase = None
        self.start_path = 0.0
        self.row_yaws = []
        # Место робота у ряда: x вдоль ряда, y вглубь клеток. Путь берём из одометрии, курс —
        # с гироскопа, если он есть. Все цели отсчитываем от центра короба.
        self.row_yaw = 0.0
        self.x = self.y = self.yaw = 0.0
        self.odom = None
        self.marker = None
        self.marker_count = 0
        # Короб не видели, а его место посчитали от конца ряда. По лидару его не уточняем.
        self.virtual = False
        self.side = 0
        self.hold_since = None
        self.mask = None
        self.last_edge = None
        self.start_count = 0
        self.votes = []
        # Разница курсов гироскопа и одометрии. Если гироскоп пропадёт, курс не прыгнет.
        self.shift = 0.0
        # Для поиска конца ряда (step_white): время последнего кадра и что нашли в кадрах —
        # путь до конца ряда, расстояние до ряда и его курс.
        self.stamp = None
        self.views = []
        # Клетку уже меняли на соседнюю, второй раз не меняем.
        self.changed = False

    def find_step(self, obs):
        """Выбрать клетку по дальнему концу ряда, а пока он далеко, ехать по полосе."""
        cfg = self.cfg
        self.see_step(obs)
        end, distance, angle = self.row(obs)
        if end < 0.2 or obs.path - self.start_path > cfg.give_up_path:
            self.log('свободная клетка не найдена, еду дальше по полосе')
            return None
        if end > cfg.empty_decide or obs.scan_xy is None:
            return self.lane(obs)
        pts = rotate(obs.scan_xy, -angle)
        depth = (distance + cfg.cell_depth[0], distance + cfg.cell_depth[1])
        pitch, inset = cfg.cell_pitch, cfg.cell_inset
        near = cell_points(pts, end - 2 * pitch + inset, end - pitch - inset, depth)
        far = cell_points(pts, end - pitch + inset, end - inset, depth)
        busy_near, busy_far = near >= cfg.marker_points, far >= cfg.marker_points
        side = cfg.empty_side if busy_near == busy_far else (1 if busy_near else -1)
        self.votes = [v for v in self.votes if v == side] + [side]
        if len(self.votes) < cfg.decide_frames:
            return self.lane(obs)
        self.side = side
        self.virtual = True
        self.row_yaw = wrap(self.course(obs) + angle)
        self.x = self.y = 0.0
        self.yaw = -angle
        self.odom = (obs.x, obs.y)
        self.marker = np.array([self.step_marker(end), distance + cfg.marker_depth])
        self.log(f'конец ряда в {end:.2f} м, до клеток {distance:.2f} м, угол '
                 f'{math.degrees(angle):.0f}, точек лидара в клетках {near} и {far}; еду в '
                 + ('дальнюю' if side > 0 else 'ближнюю'))
        self.phase = APPROACH
        return self.on_approach(obs)

    def step_marker(self, end):
        """Где вдоль ряда стоял бы короб в соседней клетке, если ряд кончается в end."""
        axis = end - self.cfg.cell_pitch * (0.5 if self.side > 0 else 1.5)
        return axis - self.side * self.cfg.cell_pitch

    def should_start(self, obs):
        if self.cfg.step_white > 0:
            if not self.see_step(obs) or len(self.views) < self.cfg.start_frames:
                return False
            self.phase = FIND
            self.start_path = obs.path
            self.votes = []
            end, distance, angle = self.row(obs)
            self.log(f'ряд клеток слева: до конца {end:.2f} м, до клеток {distance:.2f} м, '
                     f'угол {math.degrees(angle):.0f}')
            return True
        edge = self.look(obs)
        lo, hi = self.cfg.edge_distance
        ok = edge is not None and lo <= edge.distance <= hi \
            and abs(edge.angle) <= self.cfg.edge_angle
        if ok:
            # Перед краем клеток не должно быть синего, иначе прямая прошла через сами клетки.
            # И не должно быть острова: он бывает только на других прямых.
            blue = gap_light(self.mask, edge, self.cfg)
            ok = blue is not None and blue <= self.cfg.gap_blue \
                and not island_before(obs.image, edge, self.cfg)
        if not ok:
            self.start_count = 0
            return False
        self.start_count += 1
        if self.start_count < self.cfg.start_frames:
            return False
        self.phase = FIND
        self.start_path = obs.path
        self.row_yaws = [self.course(obs) + edge.angle]
        self.last_edge = edge
        self.votes = []
        self.log(f'ряд клеток слева: {edge.distance:.2f} м, угол {math.degrees(edge.angle):.1f}')
        return True

    def step(self, obs):
        handler = getattr(self, 'on_' + self.phase.lower())
        return handler(obs)

    def lane(self, obs):
        if obs.lane_linear <= 0.0:
            return 0.0, obs.lane_angular
        return obs.lane_linear, obs.lane_angular

    def on_find(self, obs):
        if self.cfg.step_white > 0:
            return self.find_step(obs)
        if obs.path - self.start_path > self.cfg.give_up_path:
            self.log('короб или свободная клетка не найдены, еду дальше по полосе')
            return None
        edge = self.look(obs)
        if edge is not None:
            self.row_yaws.append(self.course(obs) + edge.angle)
            self.last_edge = edge
        edge = self.last_edge
        if edge is None or self.mask is None:
            return self.lane(obs)
        # Точки лидара поворачиваем вдоль ряда, начало отсчёта остаётся в роботе.
        view = rotate([[self.cfg.lidar_x, 0.0]], -edge.angle)[0]
        pts = rotate(obs.scan_xy, -edge.angle) if obs.scan_xy is not None else None
        depth = edge.distance + self.cfg.marker_depth
        tol = self.cfg.marker_tolerance
        center = find_marker(pts, view, self.cfg, (depth - tol, depth + tol))
        share = None
        if center is not None and center[0] <= self.cfg.decide_ahead:
            marker = rotate([center], edge.angle)[0]
            share = probe_blue(self.mask, marker, edge, +1, self.cfg)
        virtual = False
        if share is None or self.cfg.blue_no < share < self.cfg.blue_yes:
            # По коробу решить не вышло, считаем клетки от конца ряда, если это разрешено.
            # Край клеток там уже не виден, берём последний найденный.
            choice = self.empty_choice(pts, edge)
            if choice is None:
                self.votes = []
                return self.lane(obs)
            side, center, note = choice
            marker = rotate([center], edge.angle)[0]
            virtual = True
        else:
            # За коробом видна синяя клетка — значит, он в первой (левой), а свободна следующая.
            side = 1 if share >= self.cfg.blue_yes else -1
            note = f'синего за ним {share:.2f}'
        # Решаем, только когда несколько кадров подряд показали одно и то же.
        if self.votes and (self.votes[-1][0] != side or self.votes[-1][2] != virtual
                           or np.hypot(*(self.votes[-1][1] - center)) > 0.05):
            self.votes = []
        self.votes.append((side, center, virtual))
        if len(self.votes) < self.cfg.decide_frames:
            return self.lane(obs)
        self.side = side
        self.virtual = virtual
        self.row_yaw = math.atan2(np.mean(np.sin(self.row_yaws[-10:])),
                                  np.mean(np.cos(self.row_yaws[-10:])))
        self.x = self.y = 0.0
        self.yaw = wrap(self.course(obs) - self.row_yaw)
        self.odom = (obs.x, obs.y)
        self.marker = rotate([marker], self.yaw)[0]
        self.marker_count = 1
        cell = 'правая' if self.side > 0 else 'левая'
        what = 'короба нет, отсчёт от конца ряда' if virtual else 'короб'
        self.log(f'{what}: {self.marker[0]:+.2f} вдоль ряда, {self.marker[1]:.2f} вглубь; '
                 f'{note}; свободна {cell} клетка')
        self.phase = APPROACH
        return self.on_approach(obs)

    def empty_choice(self, pts, edge):
        """Выбрать клетку без короба: (сторона, условный центр короба, запись) или None."""
        cfg = self.cfg
        if cfg.empty_decide <= 0:
            return None
        end = row_end(self.mask, edge, cfg)
        if end is None or end > cfg.empty_decide:
            return None
        depth = (edge.distance + cfg.cell_depth[0], edge.distance + cfg.cell_depth[1])
        pitch, inset = cfg.cell_pitch, cfg.cell_inset
        near = cell_points(pts, end - 2 * pitch + inset, end - pitch - inset, depth)
        far = cell_points(pts, end - pitch + inset, end - inset, depth)
        busy_near, busy_far = near >= cfg.marker_points, far >= cfg.marker_points
        if busy_near and busy_far:
            return None
        side = cfg.empty_side if not (busy_near or busy_far) else (1 if busy_near else -1)
        # Представим, что короб стоит в соседней клетке. Тогда цели считаются как обычно.
        axis = end - pitch / 2 if side > 0 else end - 1.5 * pitch
        center = np.array([axis - side * pitch, edge.distance + cfg.marker_depth])
        return side, center, f'конец ряда в {end:.2f} м, точек лидара в клетках {near} и {far}'

    def on_approach(self, obs):
        x, y, yaw = self.pose(obs)
        self.refine(obs, x, y, yaw)
        if self.cfg.step_white > 0 and self.see_step(obs):
            # Чем ближе конец ряда, тем точнее он виден.
            along = x + (self.views[-1][0] - obs.path) * math.cos(yaw)
            self.marker[0] += 0.3 * (self.step_marker(along) - self.marker[0])
        axis, _, lane = self.targets()
        err = axis - x
        if abs(err) < self.cfg.position_tolerance:
            self.phase = TURN_IN
            return 0.0, 0.0
        v = self.drive(err, self.cfg.drive_speed)
        # Держимся середины полосы. Задним ходом знак поправки обратный.
        target = clamp(-math.copysign(self.cfg.k_lateral, v) * (y - lane), 0.3)
        return v, self.heading(yaw, target)

    def on_turn_in(self, obs):
        x, y, yaw = self.pose(obs)
        command = self.turn(yaw, math.pi / 2, ENTER)
        if self.phase == ENTER and self.cfg.step_white > 0 and not self.changed \
                and self.taken(obs, x, y, yaw):
            # Издалека клетка казалась свободной, а вблизи в ней что-то стоит. Едем в соседнюю.
            axis = self.targets()[0]
            self.changed = True
            self.side = -self.side
            self.marker[0] = axis
            self.views = []
            self.log('в клетке что-то стоит, еду в соседнюю')
            self.phase = TURN_BACK
        return command

    def on_turn_back(self, obs):
        return self.turn(self.pose(obs)[2], 0.0, APPROACH)

    def on_hold(self, obs):
        self.pose(obs)
        if abs(obs.speed) >= self.cfg.still_speed:
            self.hold_since = None
        elif self.hold_since is None:
            self.hold_since = obs.now
        elif obs.now - self.hold_since >= self.cfg.hold_time:
            self.phase = EXIT
        return 0.0, 0.0

    def on_enter(self, obs):
        x, y, yaw = self.pose(obs)
        self.refine(obs, x, y, yaw)
        axis, depth, _ = self.targets()
        err = depth - y
        if err < self.cfg.position_tolerance:
            self.phase = HOLD
            self.hold_since = None
            self.log(f'стоянка: ось клетки {x - axis:+.3f}, глубина {y:.3f} (цель {depth:.3f}), '
                     f'курс {math.degrees(yaw):.1f}')
            return 0.0, 0.0
        target = math.pi / 2 + clamp(self.cfg.k_lateral * (x - axis), 0.3)
        return self.drive(err, self.cfg.drive_speed), self.heading(yaw, target)

    def on_exit(self, obs):
        x, y, yaw = self.pose(obs)
        axis, _, lane = self.targets()
        err = y - lane
        if err < self.cfg.position_tolerance:
            self.phase = TURN_OUT
            return 0.0, 0.0
        target = math.pi / 2 - clamp(self.cfg.k_lateral * (x - axis), 0.3)
        return -self.drive(err, self.cfg.drive_speed), self.heading(yaw, target)

    def on_turn_out(self, obs):
        command = self.turn(self.pose(obs)[2], 0.0, None)
        if self.phase is None:
            self.log('выехал на полосу')
            return None
        return command
