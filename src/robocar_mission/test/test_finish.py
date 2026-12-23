import math

import cv2
import numpy as np
import pytest
from robocar_mission import finish, mission
from robocar_perception import finish_line

CFG = finish.FinishConfig()
LINE = 0.0  # линия финиша (середина клетчатой полосы), м
SQUARE = (0.036, 0.053)  # клетка вдоль и поперёк дороги, м (как в симуляторе)


def hsv(h, s, v):
    return tuple(int(c) for c in cv2.cvtColor(np.uint8([[[h, s, v]]]), cv2.COLOR_HSV2BGR)[0, 0])


# Цвета пола (BGR) в симуляторе и на настоящей трассе, вторые — по фото.
SIM = {'asphalt': (97, 92, 88), 'black': (97, 92, 88), 'white': (245, 245, 245),
       'yellow': (20, 200, 240), 'zone': (122, 140, 34), 'wall': (128, 118, 110)}
REAL = {'asphalt': hsv(107, 46, 94), 'black': hsv(110, 60, 30), 'white': hsv(12, 48, 206),
        'yellow': hsv(21, 157, 230), 'zone': hsv(74, 90, 68), 'wall': hsv(104, 170, 120)}
# Пороги под настоящую трассу.
REAL_CFG = finish.FinishConfig(white_min_value=160, white_max_saturation=90,
                               zone_lower=(64, 50, 35), zone_upper=(84, 150, 110))


def ground(x, y, palette, checker=True, stripes=False, stop_line=False):
    """Цвет пола в точках (x, y): прямая вдоль x, клетки у x = LINE."""
    out = np.empty(x.shape + (3,), np.uint8)
    out[:] = palette['asphalt']
    near = LINE - SQUARE[0]
    out[x >= near + 0.198] = palette['zone']
    if checker:
        cell = np.floor((x - near) / SQUARE[0]).astype(int) \
            + np.floor((y + 0.265) / SQUARE[1]).astype(int)
        inside = (x >= near) & (x < near + 2 * SQUARE[0]) & (np.abs(y) < 0.265)
        out[inside & (cell % 2 == 0)] = palette['white']
        out[inside & (cell % 2 == 1)] = palette['black']
    if stripes:
        # Полосы вдоль дороги прямо перед финишем, как в зоне торможения.
        band = (x > near - 0.6) & (x < near) & (np.abs(y) < 0.25)
        out[band & (np.floor(y / 0.04).astype(int) % 2 == 0)] = palette['white']
    if stop_line:
        out[(x > near - 0.3) & (x < near - 0.26) & (np.abs(y) < 0.3)] = palette['white']
    out[(y > 0.295) & (y < 0.325)] = palette['yellow']
    out[(y < -0.295) & (y > -0.325)] = palette['white']
    return out


def render(axle_x, palette, lateral=0.0, yaw=0.0, cfg=CFG, size=(640, 480), **kwargs):
    """Нарисовать кадр камеры, когда ось колёс в (axle_x, lateral), а курс yaw."""
    width, height = size
    f = width / 2 / math.tan(cfg.camera_hfov / 2)
    u, v = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    xn, yn = (u - width / 2) / f, (v - height / 2) / f
    c, s = math.cos(cfg.camera_pitch), math.sin(cfg.camera_pitch)
    down = s + c * yn
    floor = down > 1e-6
    t = np.where(floor, cfg.camera_height / np.maximum(down, 1e-6), 0.0)
    fwd, left = t * (c - s * yn), -t * xn
    cx = axle_x + cfg.camera_x * math.cos(yaw)
    cy = lateral + cfg.camera_x * math.sin(yaw)
    gx = cx + fwd * math.cos(yaw) - left * math.sin(yaw)
    gy = cy + fwd * math.sin(yaw) + left * math.cos(yaw)
    image = np.empty((height, width, 3), np.uint8)
    image[:] = palette['wall']
    image[floor] = ground(gx[floor], gy[floor], palette, **kwargs)
    return image


def near_edge(axle_x):
    # Сколько по полу от камеры до ближнего края клеток, м.
    return LINE - SQUARE[0] - axle_x - CFG.camera_x


@pytest.mark.parametrize('axle_x', [-0.40, -0.30, -0.22, -0.17])
@pytest.mark.parametrize('palette, cfg', [(SIM, CFG), (REAL, REAL_CFG)])
def test_checker_distance(axle_x, palette, cfg):
    d = finish_line.checker_distance(render(axle_x, palette), cfg)
    assert d is not None and abs(d - near_edge(axle_x)) < 0.012


def test_checker_with_cut_near_edge_gives_no_distance():
    # Ближний край клеток уже слишком близко, дальность до него не измерить.
    assert near_edge(-0.12) < CFG.checker_near
    assert finish_line.checker_distance(render(-0.12, SIM), CFG) is None


@pytest.mark.parametrize('lateral, yaw', [(0.12, 0.0), (-0.12, 0.0), (0.0, 0.15),
                                          (0.0, -0.2), (0.08, -0.12)])
def test_checker_seen_off_center_and_at_angle(lateral, yaw):
    d = finish_line.checker_distance(render(-0.30, REAL, lateral, yaw), REAL_CFG)
    assert d is not None and abs(d - near_edge(-0.30)) < 0.05


@pytest.mark.parametrize('kwargs', [{'checker': False}, {'checker': False, 'stripes': True},
                                    {'checker': False, 'stop_line': True}])
@pytest.mark.parametrize('palette, cfg', [(SIM, CFG), (REAL, REAL_CFG)])
def test_no_checker_on_plain_lane_stripes_and_stop_line(kwargs, palette, cfg):
    for axle_x in (-0.6, -0.3, -0.1):
        assert finish_line.checker_distance(render(axle_x, palette, **kwargs), cfg) is None


def test_glare_spots_are_not_checker():
    image = render(-0.5, REAL, checker=False)
    rng = np.random.default_rng(3)
    for _ in range(25):
        x, y = int(rng.integers(0, 640)), int(rng.integers(260, 480))
        cv2.ellipse(image, (x, y), (int(rng.integers(5, 40)), int(rng.integers(3, 15))), 0, 0,
                    360, hsv(100, 20, 230), -1)
    assert finish_line.checker_distance(image, REAL_CFG) is None


@pytest.mark.parametrize('gain', [(0.6, 0.6, 0.6), (0.5, 0.6, 0.7), (1.0, 1.2, 1.3)])
def test_checker_with_default_thresholds_in_dim_or_bright_light(gain):
    # Тёмный зал с тёплым светом и пересвет. Клетки всё равно находятся: белое сравнивается
    # со своей строкой кадра.
    image = render(-0.30, REAL).astype(np.float32) * np.array(gain, np.float32)
    image = np.clip(image + np.random.default_rng(0).normal(0, 5, image.shape), 0, 255)
    d = finish_line.checker_distance(image.astype(np.uint8), CFG)
    assert d is not None and abs(d - near_edge(-0.30)) < 0.015


@pytest.mark.parametrize('seed', range(12))
def test_glare_stripes_and_folds_are_not_checker(seed):
    # Блики от окон и складки баннера: светлые полосы разной ширины под разными углами.
    rng = np.random.default_rng(seed)
    image = render(-0.5, REAL, checker=False)
    for _ in range(int(rng.integers(4, 10))):
        x0, x1 = rng.integers(-200, 840, 2)
        y0, y1 = rng.integers(230, 480, 2)
        cv2.line(image, (int(x0), int(y0)), (int(x1), int(y1)), hsv(100, 15, 235),
                 int(rng.integers(2, 30)))
    image = cv2.GaussianBlur(image, (0, 0), 1.0)
    assert finish_line.checker_distance(image, CFG) is None


def test_zone_fraction_depends_on_thresholds():
    image = render(LINE + 0.10, REAL, checker=False)
    assert finish_line.zone_fraction(image, CFG) < 0.1  # бирюзовые пороги симулятора
    assert finish_line.zone_fraction(image, REAL_CFG) > 0.9


def drive(station, palette, start=-2.4, end=1.0, step=0.015, frame_every=1, **kwargs):
    """Провести робота от start вперёд и вернуть, где он встал (None — не встал)."""
    x = start
    i = 0
    station.should_start(mission.Observation(now=0.0, path=0.0))
    while x < end:
        image = render(x, palette, **kwargs) if i % frame_every == 0 else None
        o = mission.Observation(now=i / 15, path=x - start, lane_linear=0.2, speed=0.2,
                                image=image, image_stamp=i / 15 if image is not None else None)
        if station.step(o) is None:
            return x
        x += step
        i += 1
    return None


@pytest.mark.parametrize('palette, cfg', [(SIM, CFG), (REAL, REAL_CFG)])
def test_station_stops_beyond_line_by_checker(palette, cfg):
    station = finish.FinishStation(cfg)
    x = drive(station, palette)
    assert 'клетчатая' in station.note
    assert abs(x - (LINE + cfg.stop_beyond)) < 0.03


def test_station_uses_zone_color_without_checker():
    station = finish.FinishStation(REAL_CFG)
    x = drive(station, REAL, checker=False)
    assert 'зона' in station.note
    assert LINE + 0.25 < x < LINE + 0.8


def test_sim_thresholds_miss_real_zone_then_path_limit_stops():
    cfg = finish.FinishConfig(max_path=2.6)
    station = finish.FinishStation(cfg)
    x = drive(station, REAL, checker=False)
    assert 'не увидел' in station.note
    assert abs(x - (-2.4 + 2.6)) < 0.02


def test_checker_before_min_path_is_ignored():
    # Станция началась у самой полосы. Клетки уже проехали, поэтому встаём по зоне.
    cfg = finish.FinishConfig(min_path=0.5, checker_min_path=0.5)
    station = finish.FinishStation(cfg)
    x = drive(station, SIM, start=-0.45)
    assert 'зона' in station.note
    assert x > LINE + 0.2


def test_checker_searched_before_zone_min_path():
    # Клетки ищем с checker_min_path, раньше, чем зону.
    cfg = finish.FinishConfig(min_path=1.2, checker_min_path=0.5)
    station = finish.FinishStation(cfg)
    x = drive(station, SIM, start=-0.45 - 0.5)
    assert 'клетчатая' in station.note
    assert abs(x - (LINE + cfg.stop_beyond)) < 0.03


def test_bad_config_rejected():
    for bad in ({'zone_lower': (90, 0, 0), 'zone_upper': (80, 255, 255)},
                {'checker_near': 0.5, 'checker_far': 0.4}, {'min_path': 4.0},
                {'square_length': (0.08, 0.02)}):
        with pytest.raises(ValueError):
            finish.FinishConfig(**bad).validate()
