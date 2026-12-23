from dataclasses import replace

import cv2
import numpy as np
import pytest
from robocar_control.pid import PID, PidConfig
from robocar_control.speed import SpeedConfig, SpeedPlanner, target_speed
from robocar_perception.lane import detect, DetectorConfig, projection


def frame(offset=0):
    image = np.full((300, 400, 3), 40, np.uint8)
    for x, color in [(100, (0, 220, 255)), (300, (250, 250, 250))]:
        cv2.line(image, (x + offset, 130), (x + offset, 299), color, 9)
    return image


@pytest.mark.parametrize('offset,sign', [(-48, 1), (48, -1)])
def test_pixel_error_and_steering_sign(offset, sign):
    road = detect(frame(offset), DetectorConfig())
    assert road.error * sign > 0.1
    assert PID(PidConfig()).update(road.error, 1.0) * sign > 0


def test_single_boundary_and_bright_background_are_not_lane():
    image = frame()
    image[:, 220:] = 255
    assert detect(image, DetectorConfig()).error is None
    assert detect(frame(), replace(DetectorConfig(), yellow_left=False)).error is None


@pytest.mark.parametrize('erase,side', [(slice(0, 200), 'white'), (slice(200, 400), 'yellow')])
def test_single_line_mode_follows_one_boundary(erase, side):
    image = frame()
    image[:, erase] = 40
    assert detect(image, DetectorConfig()).error is None
    road = detect(image, replace(DetectorConfig(), single_line=True))
    assert road.error is not None, side
    # Цель должна быть между линиями, а не на той, которую видно.
    assert 100 < road.center[0] < 300
    assert road.mode == ('right' if side == 'white' else 'left')


def curve(shift):
    """Полоса, которая уходит в сторону: вверху кадра она сдвинута на shift пикселей."""
    image = np.full((300, 400, 3), 40, np.uint8)
    for x, color in [(100, (0, 220, 255)), (300, (250, 250, 250))]:
        cv2.line(image, (x + shift, 130), (x, 299), color, 9)
    return image


def test_lookahead_direction_follows_the_lane():
    straight = detect(frame(), DetectorConfig())
    assert straight.mode == 'pair' and abs(straight.ahead) < 0.03
    left, right = detect(curve(-60), DetectorConfig()), detect(curve(60), DetectorConfig())
    # Влево — плюс, как у ошибки и скорости поворота.
    assert left.ahead > 0.15 and right.ahead < -0.15
    assert detect(np.full((300, 400, 3), 40, np.uint8), DetectorConfig()).ahead is None


def ground_line(image, cfg, color, points, width=0.03):
    """Нарисовать ленту на полу; points — (вперёд, вправо) от камеры, м."""
    h, w = image.shape[:2]
    for (f0, r0), (f1, r1) in zip(points, points[1:]):
        for k in np.linspace(0, 1, 200):
            f, r = f0 + (f1 - f0) * k, r0 + (r1 - r0) * k
            x, y = projection(w, h, np.hypot(f, r), np.arctan2(r, f), cfg)
            size = max(1, int(width * w / (2 * np.tan(cfg.camera_hfov / 2)) / f / 2))
            cv2.circle(image, (int(round(x)), int(round(y))), size, color, -1)


def road(yellow, white, marks=()):
    # Камера как на роботе: 103 мм над полом, обзор 115 градусов.
    cfg = replace(DetectorConfig(), camera_height=0.103, camera_hfov=2.0071286, min_width_m=0.30,
                  max_width_m=0.95, lane_width_m=0.60, single_line=True)
    image = np.full((480, 640, 3), 40, np.uint8)
    ground_line(image, cfg, (0, 220, 255), yellow)
    ground_line(image, cfg, (250, 250, 250), white)
    for points, width in marks:
        ground_line(image, cfg, (0, 220, 255), points, width)
    return image, cfg


def test_near_boundary_wins_over_far_pair():
    # Робот едет под углом на жёлтую ленту слева, а обе границы видно только вдалеке.
    lines = ([(0.55, -0.30), (1.20, -0.30)], [(0.55, 0.30), (1.20, 0.30)])
    near = [([(0.02, -0.30), (0.50, -0.04)], 0.03)]
    image, cfg = road(*lines, marks=near)
    plain = detect(image, cfg)
    assert plain.mode == 'pair' and abs(plain.error) < 0.1
    careful = detect(image, replace(cfg, prefer_near=True))
    # Цель уходит вправо, подальше от ближней ленты.
    assert careful.mode == 'left' and careful.error < -0.3
    # Стрелка на дороге не доходит до края кадра, за ленту её не принимаем.
    arrow = [([(0.25, -0.03), (0.45, -0.03)], 0.05)]
    image, cfg = road(*lines, marks=arrow)
    marked = detect(image, replace(cfg, prefer_near=True))
    assert marked.mode == 'pair' and abs(marked.error) < 0.1
    # Обычная полоса прямо от робота: видим обе границы, как и должно быть.
    image, cfg = road([(0.03, -0.34), (1.20, -0.34)], [(0.03, 0.34), (1.20, 0.34)])
    full = detect(image, replace(cfg, prefer_near=True))
    assert full.mode == 'pair' and abs(full.error) < 0.05


def test_pairs_survive_camera_pitch_on_a_bump():
    # Задняя опора наехала на неровность: камера смотрит на 0.07 рад ниже,
    # и полоса кажется шире.
    image, cfg = road([(0.03, -0.34), (1.20, -0.34)], [(0.03, 0.34), (1.20, 0.34)])
    tilted = replace(cfg, camera_pitch=cfg.camera_pitch - 0.07)
    narrow = detect(image, replace(tilted, max_width_m=0.80, single_line=False))
    wide = detect(image, tilted)
    assert wide.mode == 'pair' and abs(wide.error) < 0.05
    assert len(wide.pairs) > len(narrow.pairs)


def test_speed_drops_with_error_and_curve_ahead():
    cfg = SpeedConfig(speed=0.22, turn_speed=0.14, slow_error_start=0.05, slow_error_full=0.25,
                      slow_ahead_start=0.10, slow_ahead_full=0.30)
    cfg.validate()
    assert target_speed(cfg, 0.0, 0.0) == pytest.approx(0.22)
    assert target_speed(cfg, 0.05, -0.10) == pytest.approx(0.22)
    assert target_speed(cfg, -0.15, 0.0) == pytest.approx(0.18)
    assert target_speed(cfg, 0.0, -0.20) == pytest.approx(0.18)
    assert target_speed(cfg, 0.9, 0.0) == pytest.approx(0.14)
    assert target_speed(cfg, 0.0, 1.0) == pytest.approx(0.14)
    # Если turn_speed больше speed, в повороте робот не разгоняется.
    assert target_speed(replace(cfg, turn_speed=0.5), 0.9, 1.0) == pytest.approx(0.22)
    with pytest.raises(ValueError):
        replace(cfg, speed=0.5).validate()
    with pytest.raises(ValueError):
        replace(cfg, slow_error_full=0.05).validate()


def test_speed_ramps_up_slowly_and_drops_at_once():
    planner = SpeedPlanner(SpeedConfig(speed=0.22, turn_speed=0.14, accel=0.4))
    assert planner.update(0.0, 0.0, 0.0, 1.0) == pytest.approx(0.14)
    assert planner.update(0.0, 0.0, 0.0, 1.1) == pytest.approx(0.18)
    assert planner.update(0.0, 0.0, 0.0, 1.2) == pytest.approx(0.22)
    assert planner.update(0.0, 0.0, 0.0, 1.3) == pytest.approx(0.22)
    assert planner.update(0.5, 0.0, 0.3, 1.4) == pytest.approx(0.14)
    # После долгой паузы разгон начинается заново.
    assert planner.update(0.0, 0.0, 0.0, 3.0) == pytest.approx(0.14)


def test_lost_lane_holds_last_command_for_a_short_time():
    planner = SpeedPlanner(SpeedConfig(speed=0.22, turn_speed=0.14, lost_hold=0.25))
    assert planner.lost(1.0) is None  # полосу ещё не видели
    for i in range(5):
        planner.update(0.0, 0.0, 0.2, 1.0 + 0.1 * i)
    assert planner.lost(1.5) == pytest.approx((0.14, 0.2))
    assert planner.lost(1.6) == pytest.approx((0.14, 0.2))
    assert planner.lost(1.7) is None
    assert planner.lost(1.75) is None
    # Без lost_hold робот встаёт сразу.
    strict = SpeedPlanner(SpeedConfig())
    strict.update(0.0, 0.0, 0.2, 1.0)
    assert strict.lost(1.07) is None


def test_real_dt_and_reset():
    pid = PID(PidConfig(kp=0.0, ki=1.0, kd=0.0))
    assert pid.update(0.4, 1.0) == 0
    assert pid.update(0.4, 1.1) == pytest.approx(0.04)
    assert pid.update(0.4, 1.3) == pytest.approx(0.12)
    assert pid.update(0.4, 2.0) == 0


def test_derivative_and_integral_do_not_build_up_during_saturation():
    pid = PID(PidConfig(kp=2.0, ki=1.0, kd=0.0, max_angular=0.5))
    for index in range(10):
        assert pid.update(0.8, 1.0 + index * 0.1) == 0.5
    assert pid.integral == 0
    d = PID(PidConfig(kp=0.0, kd=0.2, derivative_tau=0.0))
    assert d.update(0, 1.0) == 0
    assert d.update(0.1, 1.05) == pytest.approx(0.4)
    assert d.update(0.2, 1.25) == pytest.approx(0.1)


def test_decode_rgb_with_row_padding():
    from types import SimpleNamespace

    from robocar_perception.image_codec import to_bgr

    image = SimpleNamespace(encoding='rgb8', height=2, width=1, step=4,
                            data=bytes([10, 20, 30, 0, 40, 50, 60, 0]))
    assert to_bgr(image).tolist() == [[[30, 20, 10]], [[60, 50, 40]]]
    image.step = 2
    with pytest.raises(ValueError, match='stride'):
        to_bgr(image)
