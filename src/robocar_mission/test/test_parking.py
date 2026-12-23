from dataclasses import dataclass, replace
import math

import cv2
import numpy as np
import pytest
from robocar_lidar import geometry, parking_cells
from robocar_mission import mission, parking
from robocar_mission.registry import STATIONS
from robocar_perception import parking_row

CFG = parking.ParkingConfig()
# Парковка на трассе AutoRace 2026: ряд из двух клеток, полоса идёт вдоль него по +x.
CELLS = (-1.49, -0.41, 0.478, 1.168)
DIVIDER = (-0.962, -0.94)
CELL_X = {'left': (-1.48, -0.962), 'right': (-0.94, -0.422)}
CELL_Y = (0.478, 1.158)
MARKER_X = {'left': -1.22, 'right': -0.68}
MARKER_Y = 0.85
LANE_Y = 0.04
BLUE = (154, 112, 61)
GREY = (104, 97, 90)
LIGHT = (144, 140, 137)
YELLOW = (6, 176, 247)
# Остров — светлый пол между жёлтыми лентами. Перед клетками, до y = 0.478, асфальт.
ISLAND = (-1.766, 0.45, 0.394, 1.364)
YELLOW_TAPES = [(-1.796, 0.45, 0.364, 0.394), (-1.796, 0.45, 1.364, 1.394),
                (-1.796, -1.766, 0.364, 1.394)]
# Углы корпуса относительно оси колёс, м.
BODY = [(-0.213, -0.108), (-0.213, 0.108), (0.066, 0.108), (0.066, -0.108)]


def ground(width=640, height=480, cfg=CFG):
    """Куда на полу смотрит каждый пиксель: (вперёд, влево), NaN выше горизонта."""
    f = width / (2 * math.tan(cfg.camera_hfov / 2))
    v, u = np.mgrid[0:height, 0:width].astype(float)
    a = (u - (width - 1) / 2) / f
    b = (v - (height - 1) / 2) / f
    c, s = math.cos(cfg.camera_pitch), math.sin(cfg.camera_pitch)
    den = s + b * c
    ok = den > 1e-3
    ahead = np.where(ok, cfg.camera_height * (c - b * s) / np.where(ok, den, 1.0), np.nan)
    depth = c * ahead + s * cfg.camera_height
    return cfg.camera_x + ahead, -a * depth


GROUND = ground()


def to_world(pose, fwd, left):
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    return x + c * fwd - s * left, y + s * fwd + c * left


def inside_box(wx, wy, box):
    return (wx > box[0]) & (wx < box[1]) & (wy > box[2]) & (wy < box[3])


@dataclass(frozen=True)
class Scene:
    """Как трасса выглядит в кадре: цвета (BGR), яркость, блики и короб в клетке."""

    asphalt: tuple = GREY
    island: tuple = LIGHT
    yellow: tuple = YELLOW
    blue: tuple = BLUE
    gain: float = 1.0
    # Блики, которые едут с роботом: (вперёд, влево, размер вдоль, размер поперёк, яркость).
    glare: tuple = ()
    # Короб: (в какой клетке, цвет BGR) или None.
    marker: tuple = None
    # Дальше стольких метров асфальт синий, как будто в нём отражаются синие стены.
    far_blue: float = None


SIM = Scene()
# Цвета настоящей трассы по фото.
REAL = Scene(asphalt=(94, 84, 77), island=(196, 198, 193), yellow=(88, 188, 230),
             blue=(150, 103, 76))


def project3(fwd, left, up, cfg=CFG, width=640, height=480):
    """Перевести точку (вперёд, влево, вверх) в пиксель (u, v)."""
    f = width / (2 * math.tan(cfg.camera_hfov / 2))
    c, s = math.cos(cfg.camera_pitch), math.sin(cfg.camera_pitch)
    ahead, vertical = fwd - cfg.camera_x, cfg.camera_height - up
    depth = c * ahead + s * vertical
    return ((width - 1) / 2 - f * left / depth,
            (height - 1) / 2 + f * (c * vertical - s * ahead) / depth)


def paint_box(image, pose, box, color, height=0.2):
    """Нарисовать в кадре короб, который стоит на полу."""
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    corners = []
    for wx in box[:2]:
        for wy in box[2:]:
            fwd, left = c * (wx - x) + s * (wy - y), -s * (wx - x) + c * (wy - y)
            if fwd - CFG.camera_x < 0.05:
                return  # короб сбоку или позади камеры
            corners += [project3(fwd, left, 0.0), project3(fwd, left, height)]
    hull = cv2.convexHull(np.round(np.array(corners) * 16).astype(np.int32))
    cv2.fillConvexPoly(image, hull, color, shift=4)


def render(pose, scene=SIM):
    """Нарисовать кадр: асфальт, светлый остров, жёлтые ленты и синие клетки."""
    wx, wy = to_world(pose, *GROUND)
    image = np.empty(wx.shape + (3,), np.uint8)
    image[:] = scene.asphalt
    if scene.far_blue is not None:
        with np.errstate(invalid='ignore'):
            image[GROUND[0] >= scene.far_blue] = scene.blue
    island = inside_box(wx, wy, ISLAND) & ~inside_box(wx, wy, (CELLS[0], CELLS[1], 0.3, CELLS[2]))
    image[island] = scene.island
    for tape in YELLOW_TAPES:
        image[inside_box(wx, wy, tape)] = scene.yellow
    blue = inside_box(wx, wy, CELLS) & ~((wx > DIVIDER[0]) & (wx < DIVIDER[1]))
    image[blue] = scene.blue
    if scene.marker is not None:
        paint_box(image, pose, marker_box(scene.marker[0]), scene.marker[1])
    out = image.astype(float)
    for fwd, left, a, b, amp in scene.glare:
        with np.errstate(invalid='ignore'):
            spot = np.exp(-((GROUND[0] - fwd) / a) ** 2 - ((GROUND[1] - left) / b) ** 2)
        out += amp * np.nan_to_num(spot)[..., None]
    return np.clip(out * scene.gain, 0, 255).astype(np.uint8)


def ray_box(origin, angle, box):
    """Сколько по лучу до прямоугольника (xmin, xmax, ymin, ymax); мимо — inf."""
    d = (math.cos(angle), math.sin(angle))
    lo, hi = 0.0, math.inf
    for k in range(2):
        if abs(d[k]) < 1e-12:
            if not box[2 * k] <= origin[k] <= box[2 * k + 1]:
                return math.inf
            continue
        t1 = (box[2 * k] - origin[k]) / d[k]
        t2 = (box[2 * k + 1] - origin[k]) / d[k]
        lo, hi = max(lo, min(t1, t2)), min(hi, max(t1, t2))
    return lo if lo <= hi and lo > 0 else math.inf


def marker_box(occupied):
    x = MARKER_X[occupied]
    return (x - 0.06, x + 0.06, MARKER_Y - 0.09, MARKER_Y + 0.09)


def scan(pose, occupied):
    """Скан короба; occupied — имя клетки, свой прямоугольник или None."""
    if occupied is None:
        return np.empty((0, 2))
    box = marker_box(occupied) if isinstance(occupied, str) else occupied
    origin = to_world(pose, CFG.lidar_x, 0.0)
    points = []
    for angle in np.linspace(-math.pi, math.pi, 720, endpoint=False):
        r = ray_box(origin, pose[2] + angle, box)
        if r < 12.0:
            points.append((CFG.lidar_x + r * math.cos(angle), r * math.sin(angle)))
    return np.array(points).reshape(-1, 2)


def lane_command(pose):
    """Простой регулятор полосы: держит y = LANE_Y и курс вдоль +x."""
    x, y, yaw = pose
    return 0.09, max(-0.95, min(0.95, -3.0 * (y - LANE_Y) - 2.0 * geometry.wrap(yaw)))


def simulate(occupied, start=(-1.95, LANE_Y, 0.0), seconds=90.0, cfg=CFG, gyro=True,
             scene=SIM, lag=0.0):
    """Проехать парковку в простой модели; вернуть станцию и журнал (t, поза, фаза, команда)."""
    # Одометрия занижает повороты на 6 %, как в Gazebo, и начинает не с нуля. Гироскоп точный,
    # но ноль у него тоже свой.
    odom_scale = 0.94 if gyro else 1.0
    station = parking.Parking(cfg, log=lambda text: None)
    pose = list(start)
    odom = [0.7, -0.3, 0.5]
    dt = 1 / 15
    path = 0.0
    speed = 0.0
    active = False
    log = []
    limited = real = (0.0, 0.0)
    for i in range(int(seconds / dt)):
        t = i * dt
        lane_v, lane_w = lane_command(pose)
        need_image = not active or station.phase == parking.FIND \
            or (cfg.step_white > 0 and station.phase == parking.APPROACH)
        obs = mission.Observation(
            now=t, x=odom[0], y=odom[1], yaw=odom[2], speed=speed, path=path,
            gyro_yaw=pose[2] - 1.0 if gyro else None,
            lane_linear=lane_v, lane_angular=lane_w, lane_error=0.0,
            scan_xy=scan(pose, occupied), scan_stamp=t,
            image=render(pose, scene) if need_image else None, image_stamp=t)
        if not active:
            active = station.should_start(obs)
        command = station.step(obs) if active else (lane_v, lane_w)
        if command is None:
            log.append((t, tuple(pose), 'DONE', (0.0, 0.0)))
            return station, log
        v, w = command
        log.append((t, tuple(pose), station.phase if active else 'CRUISE', (v, w)))
        if lag > 0:
            # Пределы и разгон как на роботе, потом колёса отстают от команды на lag.
            limited = tuple(a + max(-r * dt, min(r * dt, max(-m, min(m, b)) - a)) for a, b, m, r
                            in zip(limited, command, (0.25, 0.7), (0.25, 0.75)))
            real = tuple(a + (b - a) * dt / lag for a, b in zip(real, limited))
            v, w = real
        speed = v
        pose[0] += v * math.cos(pose[2]) * dt
        pose[1] += v * math.sin(pose[2]) * dt
        pose[2] = geometry.wrap(pose[2] + w * dt)
        odom[0] += v * math.cos(odom[2]) * dt
        odom[1] += v * math.sin(odom[2]) * dt
        odom[2] = geometry.wrap(odom[2] + odom_scale * w * dt)
        path += abs(v) * dt
    return station, log


def body_world(pose):
    return [to_world(pose, *corner) for corner in BODY]


def test_registered_with_config():
    assert STATIONS['PARKING'] is parking.Parking
    parking.ParkingConfig().validate()


@pytest.mark.parametrize('change', [
    {'drive_speed': 0.3}, {'blue_no': 0.7}, {'edge_near': 2.0}, {'hold_time': 0.0},
    {'edge_distance': (0.6, 0.2)},
])
def test_bad_config_rejected(change):
    with pytest.raises(ValueError):
        parking.ParkingConfig(**change).validate()


def test_projection_matches_inverse():
    fwd, left = GROUND[0][300:480:30, 0:640:40], GROUND[1][300:480:30, 0:640:40]
    u, v = parking_row.project(fwd, left, CFG)
    vv, uu = np.mgrid[300:480:30, 0:640:40]
    assert np.allclose(u, uu, atol=1e-6) and np.allclose(v, vv, atol=1e-6)


@pytest.mark.parametrize('pose', [(-1.75, LANE_Y, 0.0), (-1.6, LANE_Y + 0.05, 0.1)])
def test_near_edge_of_cells(pose):
    edge = parking_row.near_edge(parking_row.blue_mask(render(pose), CFG), CFG)
    assert edge is not None
    # Край клеток идёт вдоль +x, поэтому для робота он повёрнут на -yaw.
    assert edge.angle == pytest.approx(-pose[2], abs=0.02)
    assert edge.distance == pytest.approx(CELLS[2] - pose[1], abs=0.02)


@pytest.mark.parametrize('pose, expected', [
    ((-1.8, LANE_Y, 0.0), True),     # выезд из поворота перед парковкой
    ((-1.85, 0.08, -0.2), True),     # ещё доворачивает
    ((-2.12, 1.1, -math.pi / 2), False),  # спуск слева: клетки сбоку за островом
    ((-2.12, 1.35, -math.pi / 2), False),
    ((-1.95, 0.25, -0.75), False),   # середина поворота
    ((-1.7, LANE_Y - 0.09, -0.05), True),  # правее середины полосы: край дальше
    ((-0.2, LANE_Y, 0.0), False),    # парковка позади
    ((-1.0, 1.72, math.pi), False),  # верхняя прямая (стройка)
    # Верхняя прямая рядом с клетками: их край тоже слева и вдоль курса, но перед ним
    # жёлтая лента и светлый пол острова.
    ((0.3, 1.72, math.pi), False),
    ((-0.2, 1.72, math.pi), False),
    ((-0.45, 1.66, math.pi), False),
    ((-0.3, 1.80, math.pi + 0.15), False),
])
def test_start_only_on_parking_straight(pose, expected):
    station = parking.Parking(CFG, log=lambda text: None)
    obs = mission.Observation(now=0.0, image=render(pose))
    results = [station.should_start(obs) for _ in range(CFG.start_frames)]
    assert results == [False] * (CFG.start_frames - 1) + [expected]


def started_station(pose):
    station = parking.Parking(CFG, log=lambda text: None)
    image = render(pose)
    for _ in range(CFG.start_frames):
        started = station.should_start(mission.Observation(now=0.0, image=image))
    assert started
    return station


def test_single_spurious_frame_does_not_start():
    station = parking.Parking(CFG, log=lambda text: None)
    good = mission.Observation(now=0.0, image=render((-1.8, LANE_Y, 0.0)))
    bad = mission.Observation(now=0.0, image=render((-2.12, 1.1, -math.pi / 2)))
    for obs in (good, good, bad, good, good):
        assert not station.should_start(obs)
    assert station.should_start(good)


def test_box_center_from_visible_faces():
    size = (0.12, 0.18)
    center = np.array([0.5, 0.8])
    # Из точки (0, 0) видно две грани: ближнюю по y (0.71) и ближнюю по x (0.44).
    south = np.column_stack((np.linspace(0.44, 0.56, 10), np.full(10, 0.71)))
    west = np.column_stack((np.full(10, 0.44), np.linspace(0.71, 0.89, 10)))
    pts = np.vstack((south, west))
    assert parking_cells.box_center(pts, (0.0, 0.0), size) == pytest.approx(center, abs=1e-9)
    # Если смотреть прямо на боковую грань, видно только её.
    side = np.column_stack((np.full(10, 0.44), np.linspace(0.71, 0.89, 10)))
    assert parking_cells.box_center(side, (0.0, 0.8), size) == pytest.approx(center, abs=1e-9)


@pytest.mark.parametrize('occupied', ['left', 'right'])
def test_marker_found_and_free_cell_probed(occupied):
    pose = (-1.45, LANE_Y, 0.0)
    pts = scan(pose, occupied)
    edge = parking_row.near_edge(parking_row.blue_mask(render(pose), CFG), CFG)
    depth = edge.distance + CFG.marker_depth
    center = parking_cells.find_marker(pts, (CFG.lidar_x, 0.0), CFG, (depth - 0.15, depth + 0.15))
    expected = (MARKER_X[occupied] - pose[0], MARKER_Y - LANE_Y)
    assert center == pytest.approx(expected, abs=0.01)
    share = parking_row.probe_blue(parking_row.blue_mask(render(pose), CFG), center, edge, +1, CFG)
    assert (share >= CFG.blue_yes) if occupied == 'left' else (share <= CFG.blue_no)


def test_clusters_split_far_groups():
    a = np.column_stack((np.linspace(0, 0.1, 6), np.zeros(6)))
    b = a + (0.5, 0.0)
    groups = parking_cells.clusters(np.vstack((a, b[:4])))
    assert [len(g) for g in groups] == [6, 4]


def inside(points, xs, ys):
    return all(xs[0] < x < xs[1] and ys[0] < y < ys[1] for x, y in points)


@pytest.mark.parametrize('occupied, start, gyro', [
    ('left', (-1.95, LANE_Y, 0.0), True),
    ('right', (-1.95, LANE_Y, 0.0), True),
    ('left', (-1.85, LANE_Y + 0.06, -0.15), True),
    ('right', (-1.75, LANE_Y - 0.05, 0.1), True),
    ('right', (-1.95, LANE_Y, 0.0), False),
])
def test_parks_in_free_cell_and_returns_to_lane(occupied, start, gyro):
    station, log = simulate(occupied, start, gyro=gyro)
    assert log[-1][2] == 'DONE'
    free = 'right' if occupied == 'left' else 'left'
    held = [(t, pose) for t, pose, phase, cmd in log if phase == parking.HOLD]
    assert held and held[-1][0] - held[0][0] >= 2.0
    for _, pose in held:
        assert inside(body_world(pose), CELL_X[free], CELL_Y)
        assert pose[2] == pytest.approx(math.pi / 2, abs=0.06)
    # Короб ни разу не задели.
    box = marker_box(occupied)
    for _, pose, _, _ in log:
        assert not any(box[0] < x < box[1] and box[2] < y < box[3] for x, y in body_world(pose))
    # Робот вернулся на полосу и смотрит вдоль неё.
    end = log[-1][1]
    assert end[1] == pytest.approx(LANE_Y, abs=0.06)
    assert end[2] == pytest.approx(0.0, abs=0.05)
    assert CELL_X[free][0] < end[0] < CELL_X[free][1]


def test_gives_up_without_marker():
    pose = (-1.8, LANE_Y, 0.0)
    station = started_station(pose)
    obs = mission.Observation(now=0.1, image=render(pose), lane_linear=0.09, lane_angular=0.1,
                              scan_xy=np.zeros((0, 2)), path=0.5)
    assert station.step(obs) == (0.09, 0.1)
    obs.path = 0.5 + CFG.give_up_path + 0.01
    assert station.step(obs) is None


def test_hold_waits_for_full_stop():
    station = parking.Parking(CFG, log=lambda text: None)
    station.phase = parking.HOLD
    assert station.step(mission.Observation(now=0.0, speed=0.05)) == (0.0, 0.0)
    assert station.step(mission.Observation(now=0.5, speed=0.0)) == (0.0, 0.0)
    assert station.step(mission.Observation(now=2.9, speed=0.0)) == (0.0, 0.0)
    assert station.phase == parking.HOLD
    station.step(mission.Observation(now=3.0, speed=0.0))
    assert station.phase == parking.EXIT


def test_decision_needs_consistent_frames():
    pose = (-1.45, LANE_Y, 0.0)
    station = started_station(pose)
    image = render(pose)

    def obs(occupied):
        return mission.Observation(now=0.0, image=image, scan_xy=scan(pose, occupied),
                                   lane_linear=0.09, gyro_yaw=0.0)
    # Короб «прыгнул» в другую клетку: решения пока нет, счёт идёт заново.
    for occupied in ('left', 'left', 'right', 'right'):
        assert station.step(obs(occupied)) == (0.09, 0.0)
        assert station.phase == parking.FIND
    station.step(obs('right'))
    assert station.phase == parking.APPROACH and station.side == -1


def test_course_stays_continuous_when_gyro_drops():
    station = parking.Parking(CFG, log=lambda text: None)
    assert station.course(mission.Observation(now=0.0, yaw=1.0, gyro_yaw=1.3)) == 1.3
    # Гироскоп пропал, но курс не прыгнул: берём одометрию со сдвигом.
    assert station.course(mission.Observation(now=0.1, yaw=1.1)) == pytest.approx(1.4)


@pytest.mark.parametrize('pose, light', [((-1.7, LANE_Y, 0.0), False),
                                         ((-0.2, 1.72, math.pi), True)])
def test_floor_before_cells(pose, light):
    image = render(pose)
    edge = parking_row.near_edge(parking_row.blue_mask(image, CFG), CFG)
    # По расстоянию и углу подошла бы и верхняя прямая. Её выдаёт светлый пол перед клетками.
    assert CFG.edge_distance[0] <= edge.distance <= CFG.edge_distance[1]
    assert abs(edge.angle) <= CFG.edge_angle
    share = parking_row.gap_light(parking_row.light_mask(image, CFG), edge, CFG)
    assert (share > 0.6) if light else (share < 0.1)


def patch(scene, color, gain=1.0, glare=0, balance=(1.0, 1.0, 1.0)):
    """Нарисовать слева пятно цвета color и вернуть, что в нём считается синим."""
    image = np.full((480, 640, 3), scene.asphalt, float)
    image[210:260, 20:200] = color
    image[210:260, 20:200] += glare
    image = np.clip(image * gain * np.array(balance), 0, 255).astype(np.uint8)
    return parking_row.blue_mask(image, CFG)[215:255, 25:195]


# Тёплый свет ламп: синего меньше, красного больше (множители BGR).
WARM = (0.88, 1.0, 1.08)


@pytest.mark.parametrize('gain', [0.5, 0.7, 1.0, 1.4, 1.8])
@pytest.mark.parametrize('balance', [(1.0, 1.0, 1.0), WARM])
def test_blue_cells_and_dark_blue_asphalt_separate_at_any_brightness(gain, balance):
    # Асфальт настоящей трассы того же синего тона, что и клетки, но бледнее.
    for scene in (SIM, REAL):
        assert patch(scene, scene.asphalt, gain, balance=balance).max() == 0
        if gain <= 1.4:
            assert patch(scene, scene.blue, gain, balance=balance).min() == 255


@pytest.mark.parametrize('glare', [40, 70])
def test_glare_on_cells_keeps_them_blue_and_asphalt_not(glare):
    for scene in (SIM, REAL):
        assert patch(scene, scene.blue, glare=glare).min() == 255
        assert patch(scene, scene.asphalt, glare=glare).max() == 0


def test_noisy_dark_cells_still_blue():
    # Темно, свет тёплый, и камера шумит.
    rng = np.random.default_rng(1)
    image = np.full((480, 640, 3), REAL.asphalt, float)
    image[210:260, 20:200] = REAL.blue
    image = image * 0.6 * np.array(WARM) + rng.normal(0, 7, image.shape)
    mask = parking_row.blue_mask(np.clip(image, 0, 255).astype(np.uint8), CFG)
    assert mask[215:255, 25:195].mean() > 0.9 * 255
    assert mask[300:].mean() < 0.01 * 255


START_POSES = [
    ((-1.8, LANE_Y, 0.0), True),
    ((-1.7, LANE_Y - 0.09, -0.05), True),
    ((-2.12, 1.1, -math.pi / 2), False),
    ((-1.0, 1.72, math.pi), False),
    ((0.3, 1.72, math.pi), False),
    ((-0.2, 1.72, math.pi), False),
    ((-0.45, 1.66, math.pi), False),
]


def starts(pose, scene):
    station = parking.Parking(CFG, log=lambda text: None)
    obs = mission.Observation(now=0.0, image=render(pose, scene))
    return [station.should_start(obs) for _ in range(CFG.start_frames)][-1]


@pytest.mark.parametrize('gain', [0.55, 1.0, 1.5])
@pytest.mark.parametrize('pose, expected', START_POSES)
def test_start_with_real_colours_and_other_light(pose, expected, gain):
    # Светлый пол ищем в сравнении с асфальтом. Поэтому станция начинается в одних и тех же
    # местах и в темноте, и на пересвете.
    assert starts(pose, replace(REAL, gain=gain)) == expected


@pytest.mark.parametrize('glare', [
    ((0.7, 0.33, 0.25, 0.05, 120), (1.0, 0.36, 0.2, 0.04, 150)),  # перед клетками
    ((0.8, 0.6, 0.3, 0.15, 120),),   # на клетках
    ((0.5, 0.0, 0.3, 0.1, 150), (0.9, 0.2, 0.2, 0.1, 120)),  # на полосе
])
@pytest.mark.parametrize('scene', [SIM, REAL])
def test_glare_does_not_stop_the_start(glare, scene):
    assert starts((-1.8, LANE_Y, 0.0), replace(scene, glare=glare))


@pytest.mark.parametrize('pose', [(-2.12, 1.1, -math.pi / 2), (-0.2, 1.72, math.pi)])
def test_glare_does_not_hide_the_island(pose):
    # Даже с бликами на острове и ленте видно, что прямая не та.
    glare = ((0.7, 0.35, 0.3, 0.06, 120), (1.0, 0.3, 0.2, 0.05, 100))
    for scene in (SIM, REAL):
        assert not starts(pose, replace(scene, glare=glare))


@pytest.mark.parametrize('scene', [SIM, REAL])
def test_blue_far_floor_does_not_hide_the_edge(scene):
    # Дальше 1 м асфальт синий из-за отражения стен. Эти строки пропускаем, край находим
    # по ближним.
    assert starts((-1.8, LANE_Y, 0.0), replace(scene, far_blue=1.0))
    assert not starts((-0.2, 1.72, math.pi), replace(scene, far_blue=1.0))


@pytest.mark.parametrize('occupied', ['left', 'right'])
@pytest.mark.parametrize('colour', [(60, 170, 20), (150, 103, 76), (240, 240, 240)])
def test_marker_colour_does_not_matter(occupied, colour):
    # По регламенту короб бывает синим, зелёным или белым. Клетку выбираем по лидару
    # и по синему за коробом, так что его цвет не важен.
    station, log = simulate(occupied, scene=replace(REAL, marker=(occupied, colour)))
    free = 'right' if occupied == 'left' else 'left'
    held = [pose for t, pose, phase, cmd in log if phase == parking.HOLD]
    assert held and log[-1][2] == 'DONE'
    assert inside(body_world(held[-1]), CELL_X[free], CELL_Y)


@pytest.mark.parametrize('occupied', ['left', 'right'])
def test_parks_with_real_colours_dim_light_and_glare(occupied):
    scene = replace(REAL, gain=0.6, marker=(occupied, (240, 240, 240)),
                    glare=((0.7, 0.33, 0.25, 0.05, 120), (0.6, 0.0, 0.3, 0.1, 150)))
    station, log = simulate(occupied, scene=scene)
    free = 'right' if occupied == 'left' else 'left'
    held = [pose for t, pose, phase, cmd in log if phase == parking.HOLD]
    assert held and inside(body_world(held[-1]), CELL_X[free], CELL_Y)


# На настоящей трассе клетки бледные, зато в полтора раза светлее асфальта.
PALE = Scene(asphalt=(100, 86, 79), island=(205, 208, 205), yellow=(127, 177, 208),
             blue=(175, 133, 123))
TRACK = replace(CFG, blue_lower=(92, 25, 50), blue_s_margin=5, blue_chroma_ratio=1.15,
                blue_value_ratio=1.35, empty_decide=0.7)


def test_pale_cells_need_value_ratio():
    pose = (-1.75, LANE_Y, 0.0)
    image = render(pose, PALE)
    assert parking_row.near_edge(parking_row.blue_mask(image, CFG), CFG) is None
    edge = parking_row.near_edge(parking_row.blue_mask(image, TRACK), TRACK)
    assert edge is not None and edge.distance == pytest.approx(CELLS[2] - LANE_Y, abs=0.02)
    # Блик светлее асфальта, но не насыщеннее, поэтому это не клетка.
    glare = replace(PALE, glare=((0.8, 0.5, 0.3, 0.3, 60.0),))
    far = render((0.5, LANE_Y, 0.0), glare)
    assert not parking_row.blue_mask(far, TRACK).any()


def test_value_ratio_keeps_sim_cells():
    pose = (-1.75, LANE_Y, 0.0)
    old = parking_row.blue_mask(render(pose), CFG)
    new = parking_row.blue_mask(render(pose), replace(CFG, blue_value_ratio=1.35))
    assert old.any() and np.array_equal(old, new)


@pytest.mark.parametrize('x, tolerance', [(-1.5, 0.08), (-1.2, 0.05), (-1.05, 0.03)])
def test_row_end_measured(x, tolerance):
    # Край клеток нашли заранее, у конца ряда его уже не видно.
    edge = parking_row.near_edge(parking_row.blue_mask(render((-1.6, LANE_Y, 0.0)), CFG), CFG)
    end = parking_row.row_end(parking_row.blue_mask(render((x, LANE_Y, 0.0)), CFG), edge, CFG)
    assert end == pytest.approx(CELLS[1] - x, abs=tolerance)


def test_row_end_not_at_divider_or_before_cells():
    # Весь ряд ещё впереди. Конец либо слишком далеко, либо найден за второй клеткой.
    pose = (-1.95, LANE_Y, 0.0)
    mask = parking_row.blue_mask(render(pose), CFG)
    edge = parking_row.near_edge(mask, CFG)
    end = parking_row.row_end(mask, edge, CFG)
    assert end is None or end == pytest.approx(CELLS[1] - pose[0], abs=0.04)


def parked_pose(log):
    return next(pose for _, pose, phase, _ in log if phase == parking.HOLD)


def inside_cell(pose, cell):
    xs, ys = zip(*body_world(pose))
    return CELL_X[cell][0] < min(xs) and max(xs) < CELL_X[cell][1] \
        and CELL_Y[0] < min(ys) and max(ys) < CELL_Y[1]


def test_empty_cells_skipped_by_default():
    station, log = simulate(None, seconds=40.0)
    assert log[-1][2] == 'DONE' and all(phase != parking.HOLD for _, _, phase, _ in log)


@pytest.mark.parametrize('scene, cfg', [(SIM, replace(CFG, empty_decide=0.7)), (PALE, TRACK)])
def test_empty_cells_park_in_far_cell(scene, cfg):
    station, log = simulate(None, cfg=cfg, scene=scene)
    assert log[-1][2] == 'DONE' and station.side == 1 and station.virtual
    assert inside_cell(parked_pose(log), 'right')


def test_empty_cells_near_cell_on_request():
    station, log = simulate(None, cfg=replace(CFG, empty_decide=0.7, empty_side=-1))
    assert log[-1][2] == 'DONE' and inside_cell(parked_pose(log), 'left')


@pytest.mark.parametrize('occupied, free', [('left', 'right'), ('right', 'left')])
def test_other_obstacle_takes_free_cell(occupied, free):
    # Вместо короба 12 x 18 см стоит большой блок 30 x 25 см.
    x = MARKER_X[occupied]
    block = (x - 0.15, x + 0.15, MARKER_Y - 0.12, MARKER_Y + 0.13)
    assert simulate(block, seconds=40.0)[1][-1][2] == 'DONE'
    station, log = simulate(block, cfg=replace(CFG, empty_decide=0.7))
    assert station.virtual and inside_cell(parked_pose(log), free)


@pytest.mark.parametrize('occupied', ['left', 'right'])
def test_box_logic_first_with_fallback_enabled(occupied):
    station, log = simulate(occupied, cfg=replace(CFG, empty_decide=0.7))
    assert not station.virtual
    assert inside_cell(parked_pose(log), 'right' if occupied == 'left' else 'left')


@pytest.mark.parametrize('change', [
    {'empty_side': 0}, {'empty_decide': -1.0}, {'end_gap': 0.0}, {'cell_inset': 0.3},
    {'empty_range': (1.0, 0.5)}, {'blue_value_ratio': -1.0},
])
def test_bad_empty_config_rejected(change):
    with pytest.raises(ValueError):
        parking.ParkingConfig(**change).validate()


# Глянцевый пол: асфальт отражает синюю стену и почти того же цвета, что клетки.
GLOSSY = Scene(asphalt=(91, 74, 55), island=(205, 206, 204), yellow=(130, 180, 215),
               blue=(178, 122, 72), glare=((0.5, 0.0, 0.5, 0.06, 50.0),))
STEP = replace(TRACK, step_white=1.25, empty_decide=0.95, drive_speed=0.15, min_speed=0.07,
               position_tolerance=0.03, turn_rate=0.7, min_turn=0.4, k_heading=1.5,
               yaw_tolerance=0.12)


@pytest.mark.parametrize('x, yaw', [(-1.5, 0.0), (-1.3, 0.1), (-1.1, -0.1)])
def test_row_end_by_white_field_behind_cells(x, yaw):
    edge, end = parking_row.row_step(render((x, LANE_Y, yaw), GLOSSY), STEP)
    assert end == pytest.approx(CELLS[1] - x, abs=0.05)
    assert edge.angle == pytest.approx(-yaw, abs=0.04)
    assert edge.distance == pytest.approx(CELLS[2] - LANE_Y, abs=0.04)


@pytest.mark.parametrize('pose', [(0.2, LANE_Y, 0.0), (-3.0, LANE_Y, 0.0)])
def test_white_field_without_cells_is_not_a_row(pose):
    assert parking_row.row_step(render(pose, GLOSSY), STEP) is None


@pytest.mark.parametrize('occupied, free', [(None, 'right'), ('left', 'right'), ('right', 'left')])
@pytest.mark.parametrize('lag', [0.3, 0.6])
def test_parks_on_glossy_floor_with_slow_drive(occupied, free, lag):
    station, log = simulate(occupied, cfg=STEP, scene=GLOSSY, lag=lag)
    assert inside_cell([pose for _, pose, phase, _ in log if phase == parking.HOLD][-1], free)
    t, pose, phase, _ = log[-1]
    assert phase == 'DONE' and abs(pose[1] - LANE_Y) < 0.10 and abs(pose[2]) < 0.35


@pytest.mark.parametrize('wrong', ['left', 'right'])
def test_changes_cell_when_it_is_taken(wrong):
    # Станция по ошибке выбрала занятую клетку и замечает это только у входа.
    side = -1 if wrong == 'left' else 1

    class Blind(parking.Parking):
        def find_step(self, obs):
            command = super().find_step(obs)
            if self.phase == parking.APPROACH and self.side != side:
                axis = self.targets()[0]
                self.marker[0], self.side = axis, side
            return command

    original, parking.Parking = parking.Parking, Blind
    try:
        station, log = simulate(wrong, cfg=STEP, scene=GLOSSY, lag=0.4)
    finally:
        parking.Parking = original
    assert station.changed and log[-1][2] == 'DONE'
    held = [pose for _, pose, phase, _ in log if phase == parking.HOLD][-1]
    assert inside_cell(held, 'right' if wrong == 'left' else 'left')
