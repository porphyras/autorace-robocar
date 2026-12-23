"""Стейт-машина заезда без ROS: старт по зелёному, торможение и станции по порядку."""

from collections import deque
from dataclasses import dataclass
import math

from robocar_perception import brake_zone as brake

WAIT_GREEN = 'WAIT_GREEN'
RUNUP = 'RUNUP'
BRAKE_STOP = 'BRAKE_STOP'
CRUISE = 'CRUISE'
DONE = 'DONE'
BASE_STATES = (WAIT_GREEN, RUNUP, BRAKE_STOP, CRUISE, DONE)


@dataclass(frozen=True)
class MissionConfig:
    green_frames: int = 3
    runup_speed: float = 0.28
    # Сколько оси колёс ехать от старта до середины зоны торможения, м.
    brake_distance: float = 2.72
    # Тормозной путь на скорости runup_speed, м. На столько раньше даём команду «стоп».
    # На меньшей скорости он уменьшается как её квадрат.
    stop_margin: float = 0.0
    # Сколько стоять после полной остановки, с. По регламенту не меньше 1 с.
    stop_time: float = 1.5
    still_speed: float = 0.005

    def validate(self):
        if self.green_frames < 1:
            raise ValueError('green_frames должен быть не меньше 1')
        values = (self.runup_speed, self.brake_distance, self.stop_time, self.still_speed)
        if not all(math.isfinite(v) and v > 0 for v in values):
            raise ValueError('скорость, дистанция и время стоянки должны быть положительными')
        if not 0 <= self.stop_margin < self.brake_distance:
            raise ValueError('stop_margin вне [0, brake_distance)')


@dataclass
class Observation:
    """Всё, что известно на одном шаге: время ROS, расстояния в метрах, углы в радианах."""

    now: float
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0
    speed: float = 0.0
    # Скорость поворота по одометрии, рад/с.
    yaw_rate: float = 0.0
    # Сколько проехали после зелёного, м.
    path: float = 0.0
    # Команда регулятора полосы и его ошибка. None — полосы не видно.
    lane_linear: float = 0.0
    lane_angular: float = 0.0
    lane_error: float = None
    # Курс по гироскопу, None — гироскопа нет. На разворотах на месте он точнее одометрии.
    gyro_yaw: float = None
    # Точки лидара (x, y) относительно робота или None.
    scan_xy: object = None
    scan_stamp: float = None
    # Последний кадр камеры (BGR) или None.
    image: object = None
    image_stamp: float = None


class Station:
    """Одна станция трассы: сама решает, когда начаться, и ведёт робота до конца."""

    name = 'STATION'
    # True у финиша: после него робот стоит до конца попытки.
    final = False

    def should_start(self, obs):
        return False

    def step(self, obs):
        """Команда (linear, angular) или None, когда станция пройдена."""
        return None


class Mission:

    def __init__(self, cfg, stations=(), state=WAIT_GREEN, min_paths=(), gaps=(),
                 brake_cfg=None, give_up=()):
        self.cfg = cfg
        # Настройки поиска зоны торможения в кадре. None — тормозим по одометрии.
        self.brake_cfg = brake_cfg if brake_cfg is not None and brake_cfg.use_camera else None
        self.brake_grid = None
        self.brake_stamp = None
        self.brake_targets = deque(maxlen=brake_cfg.median_frames if brake_cfg else 1)
        # Где середина зоны торможения. Сначала это brake_distance, потом уточняем по кадрам.
        self.brake_target = cfg.brake_distance
        self.brake_frames = 0
        self.stations = list(stations)
        # Станция начинается не раньше min_paths[i] м от старта и gaps[i] м после предыдущей.
        # Она смотрит только в кадр и вдали от своего места может ошибиться. Если заезд
        # начат не с ожидания зелёного, этих ограничений нет.
        self.min_paths = list(min_paths) or [0.0] * len(self.stations)
        self.gaps = list(gaps) or [0.0] * len(self.stations)
        # Если станция не нашлась за give_up[i] м после предыдущей, пропускаем её, иначе
        # не начнутся и все следующие. 0 — ждать до конца.
        self.give_up = list(give_up) or [0.0] * len(self.stations)
        if len(self.min_paths) != len(self.stations) or len(self.gaps) != len(self.stations) \
                or len(self.give_up) != len(self.stations):
            raise ValueError('min_paths, gaps и give_up должны быть по одному на станцию')
        self.missed = []
        self.guards = state == WAIT_GREEN
        self.prev_end = 0.0
        names = [s.name for s in self.stations]
        if state not in BASE_STATES and state not in names:
            raise ValueError(f'неизвестное состояние {state}')
        self.next = 0
        self.active = None
        if state in names:
            # Отладка одной станции: сразу едем по полосе и ждём, когда она начнётся.
            self.next = names.index(state)
            state = CRUISE
        self.base = state
        self.green_seen = 0
        self.path = 0.0
        self.last_xy = None
        self.stop_since = None

    @property
    def state(self):
        return self.active.name if self.active is not None else self.base

    def on_light(self, light):
        if self.base != WAIT_GREEN:
            return
        self.green_seen = self.green_seen + 1 if light == 'green' else 0
        if self.green_seen >= self.cfg.green_frames:
            self.base = RUNUP
            self.path = 0.0

    def on_odom(self, now, x, y, speed):
        # Путь считаем только после зелёного.
        if self.base not in (WAIT_GREEN, DONE) and self.last_xy is not None:
            self.path += math.hypot(x - self.last_xy[0], y - self.last_xy[1])
        self.last_xy = (x, y)
        # Время стоянки идёт с момента, когда робот действительно встал.
        if self.base == BRAKE_STOP and self.stop_since is None \
                and abs(speed) < self.cfg.still_speed:
            self.stop_since = now

    def refine_brake(self, obs):
        """Уточнить, где тормозить, по краям зоны в новом кадре."""
        cfg = self.brake_cfg
        if cfg is None or obs.image is None or obs.image_stamp == self.brake_stamp:
            return
        self.brake_stamp = obs.image_stamp
        if self.path < self.cfg.brake_distance - cfg.search_distance:
            return
        if self.brake_grid is None:
            self.brake_grid = brake.ground_grid(obs.image.shape, cfg)
        near, far = brake.zone_edges(obs.image, cfg, self.brake_grid)
        rest = brake.rest_to_center(near, far, cfg)
        if rest is None:
            return
        # Кадр снят чуть раньше, и робот с тех пор немного проехал.
        lag = 0.0 if obs.image_stamp is None else obs.now - obs.image_stamp
        target = self.path + rest - abs(obs.speed) * min(max(lag, 0.0), cfg.max_lag)
        if abs(target - self.cfg.brake_distance) > cfg.max_correction:
            return
        self.brake_frames += 1
        self.brake_targets.append(target)
        self.brake_target = sorted(self.brake_targets)[len(self.brake_targets) // 2]

    def stop_path(self, speed):
        """Тормозной путь на текущей скорости."""
        return self.cfg.stop_margin * min(1.0, (speed / self.cfg.runup_speed) ** 2)

    @property
    def brake_note(self):
        """Откуда взяли точку остановки, для журнала."""
        if self.brake_frames:
            return f'середина зоны на {self.brake_target:.2f} м по {self.brake_frames} кадрам'
        return f'середина зоны на {self.brake_target:.2f} м по одометрии'

    def step(self, obs):
        """Команда (linear, angular) на этом шаге."""
        obs.path = self.path
        if self.base == RUNUP:
            self.refine_brake(obs)
            if self.path >= self.brake_target - self.stop_path(obs.speed):
                self.base = BRAKE_STOP
                self.stop_since = None
        if self.base == BRAKE_STOP and self.stop_since is not None \
                and obs.now - self.stop_since >= self.cfg.stop_time:
            self.base = CRUISE
        if self.base in (WAIT_GREEN, BRAKE_STOP, DONE):
            return 0.0, 0.0
        if self.base == RUNUP:
            if obs.lane_linear <= 0.0:
                return 0.0, obs.lane_angular  # полоса потеряна: стоим или ищем
            return self.cfg.runup_speed, obs.lane_angular
        return self.cruise(obs)

    def allowed(self, i):
        if not self.guards:
            return True
        return self.path >= self.min_paths[i] and self.path - self.prev_end >= self.gaps[i]

    def skip_missed(self):
        i = self.next
        if self.guards and i < len(self.stations) and self.give_up[i] > 0 \
                and self.path - self.prev_end >= self.give_up[i]:
            self.missed.append(self.stations[i].name)
            self.next += 1
            self.prev_end = self.path

    def cruise(self, obs):
        if self.active is None:
            self.skip_missed()
        if self.active is None and self.next < len(self.stations) and self.allowed(self.next) \
                and self.stations[self.next].should_start(obs):
            self.active = self.stations[self.next]
        if self.active is not None:
            command = self.active.step(obs)
            if command is not None:
                return command
            if self.active.final:
                self.base = DONE
            self.active = None
            self.next += 1
            self.prev_end = self.path
            if self.base == DONE:
                return 0.0, 0.0
        if obs.lane_linear <= 0.0:
            return 0.0, obs.lane_angular
        return obs.lane_linear, obs.lane_angular
