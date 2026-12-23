"""Станция «Стройка»: когда начать объезд, что делать на каждом шаге, когда закончить."""

from collections import deque
from dataclasses import dataclass, replace
import math

from robocar_control.block_path import BlockDriver, BlockPathConfig, path_end, steer
from robocar_lidar.blocks import BlocksConfig, BlockTracker, find_blocks, nominal_layout
from robocar_lidar.scan import corridor_range, smooth_scan
from robocar_mission.mission import Station


@dataclass(frozen=True)
class ConstructionConfig(BlocksConfig, BlockPathConfig):
    """Настройки станции; остальные поля лежат в BlocksConfig и BlockPathConfig."""

    # Если шаг между блоками меньше, не проехать: следующий блок окажется в коридоре защиты
    # слишком близко. Станция встаёт и пишет об этом в журнал. 0 — ехать при любом шаге.
    least_step: float = 0.0
    # Станция включается, когда до первого блока осталось от min_start_distance
    # до start_distance м.
    start_distance: float = 0.80
    min_start_distance: float = 0.25
    # Если робот дальше от оси полосы, станция не включается, м.
    max_start_offset: float = 0.30
    # Сколько сканов подряд должны показать первый блок с одной и той же стороны.
    confirm_scans: int = 2
    # Сколько ещё метров ехать прямо после выхода, если полосы не видно.
    release_extra: float = 0.15
    # Сколько метров можно проехать без поправки по лидару. Потом станция отдаёт управление.
    max_blind_path: float = 0.35

    def validate(self):
        positive = (self.block_spacing, self.block_offset, self.block_length, self.block_width,
                    self.robot_half_width, self.amplitude, self.pass_gap, self.entry_length,
                    self.exit_length, self.min_entry, self.speed, self.min_speed, self.max_angular,
                    self.angular_accel, self.heading_gain, self.lookahead,
                    self.max_approach, self.start_distance, self.max_start_offset,
                    self.max_start_heading,
                    self.max_range, self.cluster_gap, self.max_cluster_size, self.fit_gate,
                    self.inlier_distance, self.max_rms, self.lane_half_width, self.focus_length,
                    self.track_rms, self.max_blind_path, self.corridor_slow,
                    self.corridor_half_width, self.corridor_turn, self.corridor_budget,
                    self.pivot_slope, self.pivot_side, self.pivot_gain, self.pivot_turn,
                    self.pivot_tolerance)
        if not all(math.isfinite(v) and v > 0 for v in positive):
            raise ValueError('размеры, скорости и допуски стройки должны быть положительными')
        if not 0 <= self.min_start_distance < self.start_distance:
            raise ValueError('min_start_distance вне [0, start_distance)')
        if min(self.release_extra, self.exit_settle, self.far_weight, self.turn_lag,
               self.layout_sigma, self.step_sigma, self.bend_share, self.least_gap,
               self.least_step, self.pivot_step, self.pivot_lead) < 0 \
                or not math.isfinite(self.focus_ahead) or not 0 < self.fit_gain <= 1:
            raise ValueError('release_extra, exit_settle, far_weight, turn_lag, layout_sigma, '
                             'step_sigma, bend_share, least_gap, least_step, pivot_step, '
                             'pivot_lead >= 0, '
                             'fit_gain в (0, 1]')
        if not 0 <= self.corridor_stop < self.corridor_slow:
            raise ValueError('corridor_stop вне [0, corridor_slow)')
        if self.entry_length < self.min_entry:
            raise ValueError('entry_length должен быть не меньше min_entry')
        if not 0 < self.path_share < 1 or self.min_speed > self.speed:
            raise ValueError('path_share вне (0, 1) или min_speed больше speed')
        if self.median_window < 1 or self.median_window % 2 == 0:
            raise ValueError('median_window должен быть нечётным и не меньше 1')
        if not 0 <= self.max_stray_fraction < 1 or not 0 < self.count_share <= 1:
            raise ValueError('max_stray_fraction вне [0, 1) или count_share вне (0, 1]')
        if not self.rival_ratio >= 1:
            raise ValueError('rival_ratio должен быть не меньше 1')
        if min(self.min_cluster_points, self.min_points, self.min_block_points,
               self.confirm_scans) < 1:
            raise ValueError('число точек и сканов должно быть не меньше 1')
        # На вершине змейки корпус должен пройти мимо блока.
        if self.amplitude <= self.block_width / 2 - self.block_offset + self.robot_half_width:
            raise ValueError('amplitude слишком мала: корпус заденет блок')


class Construction(BlockTracker, BlockDriver, Station):
    """Объезд трёх блоков."""

    name = 'CONSTRUCTION'
    Config = ConstructionConfig

    def __init__(self, cfg=None):
        self.cfg = cfg if cfg is not None else ConstructionConfig()
        self.cfg.validate()
        self.side = 0
        # Расстановка блоков, уточнённая по скану. None — верим разметке.
        self.layout = None
        self.seen = 0
        # Поворот и сдвиг, чтобы переводить одометрию в координаты стройки.
        self.turn = 0.0
        self.shift = (0.0, 0.0)
        # Откуда начали заход: x, y и наклон в координатах стройки.
        self.entry = None
        self.history = deque(maxlen=40)
        self.last_scan = None
        # Сколько проехали без поправки по лидару, м.
        self.blind = 0.0
        # Что станция делает сейчас, для журнала.
        self.note = ''
        # Робот стоит и отворачивает от блока.
        self.turning = False
        # Едем ли по ломаной, сколько вершин уже прошли и поворачиваем ли сейчас на месте.
        self.broken = False
        self.corner = 0
        self.pivoting = False
        # Где начали отворачивать от блока и на сколько уже повернулись, рад.
        self.turn_pose = None
        self.turned = 0.0

    def should_start(self, obs):
        if not self.new_scan(obs):
            return False
        found = find_blocks(smooth_scan(obs.scan_xy, self.cfg), self.cfg)
        if found is None:
            self.seen = 0
            return False
        pose, side, layout = found
        # Ждём, пока несколько сканов подряд покажут первый блок с одной стороны.
        self.seen = self.seen + 1 if side == self.side else 1
        self.side = side
        cfg = self.cfg
        self.layout = layout if cfg.layout_sigma > 0 else None
        if self.seen < cfg.confirm_scans \
                or not -cfg.start_distance <= pose[0] <= -cfg.min_start_distance \
                or abs(pose[1]) > cfg.max_start_offset or abs(pose[2]) > cfg.max_start_heading:
            return False
        self.anchor(self.odom_at(obs.scan_stamp), pose)
        self.blind = 0.0
        # Заход начинаем с того места и курса, где робот сейчас.
        x, y, th = self.from_odom(obs.x, obs.y, obs.yaw)
        self.entry = (x, y, math.tan(max(-0.6, min(0.6, th))))
        s1, s2, *offsets = nominal_layout(cfg) if self.layout is None else self.layout
        self.note = (f'первый блок {"слева" if side > 0 else "справа"} в {-x:.2f} м, робот '
                     f'{y:+.2f} м от оси, курс {math.degrees(th):+.0f}; шаги {s1:.2f} и {s2:.2f}, '
                     'смещения ' + ' '.join(f'{v:.2f}' for v in offsets))
        return True

    def step(self, obs):
        if self.new_scan(obs):
            self.correct(obs)
        pose = self.from_odom(obs.x, obs.y, obs.yaw)
        cfg = self.cfg
        if self.layout is not None and not self.broken and pose[0] < -cfg.min_entry \
                and min(self.layout[:2]) < cfg.pivot_step:
            # Издалека третий блок закрыт, поэтому шаги уточняются до самого первого блока.
            # Дальше способ проезда уже не меняем.
            self.broken = True
            self.note = (f'тесно, шаги {self.layout[0]:.2f} и {self.layout[1]:.2f} м: '
                         'еду с поворотами на месте')
        # Блоков давно нет там, где они должны быть. Где робот, непонятно, вслепую не едем.
        if self.blind > cfg.max_blind_path:
            return None
        # path() выбирает ломаную или змейку по pivot_step, а мы уже решили, как ехать.
        cfg = replace(cfg, pivot_step=math.inf if self.broken else 0.0)
        done = path_end(cfg, self.layout) + cfg.exit_settle
        # Объехали. Отдаём управление, как только видно полосу, а без неё — чуть дальше.
        if pose[0] >= done and (obs.lane_error is not None
                                or pose[0] >= done + cfg.release_extra):
            return None
        if self.layout is not None and min(self.layout[:2]) < cfg.least_step \
                and pose[0] < -cfg.min_entry:
            self.note = (f'блоки стоят слишком тесно: шаги {self.layout[0]:.2f} и '
                         f'{self.layout[1]:.2f} м, нужно от {cfg.least_step:.2f}; стою')
            return 0.0, 0.0
        if self.broken:
            command = self.broken_line(obs, pose, cfg)
            if command is not None:
                return command
        command = steer(pose, self.side, cfg, obs.speed, obs.yaw_rate, self.entry, self.layout)
        if cfg.corridor_stop > 0 and not self.broken:
            command = self.keep_clear(corridor_range(obs.scan_xy, cfg), pose, command)
        return command
