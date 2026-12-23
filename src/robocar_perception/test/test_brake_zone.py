import math

import cv2
import numpy as np
import pytest
from robocar_mission import mission
from robocar_perception import brake_zone

CFG = brake_zone.BrakeConfig()
# Цвета симулятора в HSV: зона разгона, фон зоны торможения, её жёлтые полоски, асфальт.
TEAL, BROWN, YELLOW, ASPHALT = (86, 192, 141), (19, 92, 129), (25, 212, 248), (105, 36, 100)
# Те же четыре цвета на настоящей трассе, фон зоны там бледный. Жёлтых полосок пять: первая
# в 4 см от края, шаг 6.3 см, ширина 1.3 см.
REAL = ((87, 56, 122), (17, 50, 122), (18, 105, 225), (106, 50, 98))
REAL_STRIPES = (0.0395, 0.063, 0.013, 5)
# Поиск зоны по теплоте цвета. Наклон и высота — как у выпрямленного кадра настоящей камеры.
WARM = brake_zone.BrakeConfig(warm_contrast=0.2, stripe_step=0.063, camera_pitch=0.12,
                              camera_height=0.093)


def bgr(hsv):
    return cv2.cvtColor(np.uint8([[hsv]]), cv2.COLOR_HSV2BGR)[0, 0]


def striped(d, stripes):
    if stripes is True:
        return d % 0.07 > 0.05
    first, period, width, count = stripes
    return d >= first and (d - first) % period < width and (d - first) // period < count


def floor_image(near, depth=0.36, stripes=True, glare=None, spot=None, cfg=CFG,
                shape=(480, 640), colors=(TEAL, BROWN, YELLOW, ASPHALT), paint=None):
    """Нарисовать пол, где зона торможения начинается в near м от камеры (может быть < 0)."""
    before, zone, stripe, after = colors
    height, width = shape
    f = width / 2 / math.tan(cfg.camera_hfov / 2)
    c, s = math.cos(cfg.camera_pitch), math.sin(cfg.camera_pitch)
    image = np.full((height, width, 3), 120, np.uint8)
    for row in range(height):
        t = (row + 0.5 - height / 2) / f
        if t * c + s <= 0:
            continue  # выше горизонта
        d = cfg.camera_height * (c - t * s) / (t * c + s)
        if d < near:
            color = before
        elif d >= near + depth:
            color = after
        elif stripes and striped(d - near, stripes):
            color = stripe
        else:
            color = zone
        if glare is not None and glare[0] <= d < glare[1]:
            # Блик делает пол ярче и бледнее, а тон не меняет.
            color = (color[0], 30, 235) if len(glare) < 3 else glare[2]
        if spot is not None and spot[0] <= d < spot[1]:
            color = zone
        if paint is not None:
            color = paint(d) or color
        image[row] = bgr(color)
    return image


def real_floor(near, cfg=WARM, **kwargs):
    return floor_image(near, stripes=REAL_STRIPES, colors=REAL, cfg=cfg, **kwargs)


def light(image, gain=1.0, blue=1.0):
    """Тот же кадр при другом свете: яркость x gain, синий канал x blue."""
    out = image.astype(np.float32) * gain
    out[..., 0] *= blue
    return np.clip(out, 0, 255).astype(np.uint8)


@pytest.mark.parametrize('near', [0.6, 0.45, 0.3, 0.15])
def test_both_edges_seen(near):
    found = brake_zone.zone_edges(floor_image(near), CFG)
    assert found[0] == pytest.approx(near, abs=0.02)
    assert found[1] == pytest.approx(near + 0.36, abs=0.04)


def test_near_edge_under_camera_leaves_far_edge():
    near, far = brake_zone.zone_edges(floor_image(-0.1), CFG)
    assert near is None
    assert far == pytest.approx(0.26, abs=0.01)


def test_far_zone_gives_near_edge_only():
    near, far = brake_zone.zone_edges(floor_image(0.8), CFG)
    assert near == pytest.approx(0.8, abs=0.04)
    assert far is None


def test_no_zone_in_frame():
    assert brake_zone.zone_edges(floor_image(3.0), CFG) == (None, None)
    # Камера уже за зоной.
    assert brake_zone.zone_edges(floor_image(-0.5), CFG) == (None, None)


def test_band_of_wrong_depth_is_not_the_zone():
    assert brake_zone.zone_edges(floor_image(0.3, depth=0.15), CFG) == (None, None)
    assert brake_zone.zone_edges(floor_image(0.3, depth=0.50), CFG) == (None, None)
    assert brake_zone.zone_edges(floor_image(0.3, depth=0.04), CFG) == (None, None)


@pytest.mark.parametrize('glare', [(0.40, 0.42), (0.38, 0.50)])
def test_glare_inside_zone_does_not_split_it(glare):
    near, far = brake_zone.zone_edges(floor_image(0.3, glare=glare), CFG)
    assert near == pytest.approx(0.3, abs=0.02)
    assert far == pytest.approx(0.66, abs=0.04)


def test_zone_mostly_under_glare_is_still_found():
    # Тёплыми остались только первые 7 см зоны, дальше до самого края блик.
    near, far = brake_zone.zone_edges(floor_image(0.3, glare=(0.37, 0.66)), CFG)
    assert near == pytest.approx(0.3, abs=0.02)
    assert far == pytest.approx(0.66, abs=0.04)
    # Блик, в котором нет ни одного тёплого ряда, — не зона.
    assert brake_zone.zone_edges(floor_image(3.0, glare=(0.3, 0.66, (25, 30, 235))), CFG) \
        == (None, None)
    # Блик, засвеченный добела, зону на две не делит.
    near, far = brake_zone.zone_edges(floor_image(0.3, glare=(0.40, 0.50, (0, 0, 255))), CFG)
    assert (near, far) == (pytest.approx(0.3, abs=0.02), pytest.approx(0.66, abs=0.04))


def test_glare_is_not_taken_for_the_far_edge():
    # Ближний край уже под камерой, а блик посреди зоны. Дальний край надо искать за бликом.
    near, far = brake_zone.zone_edges(floor_image(-0.05, glare=(0.12, 0.20)), CFG)
    assert near is None
    assert far == pytest.approx(0.31, abs=0.01)


def test_warm_spot_before_zone_is_skipped():
    near, far = brake_zone.zone_edges(floor_image(0.45, spot=(0.20, 0.24)), CFG)
    assert near == pytest.approx(0.45, abs=0.02)
    assert far == pytest.approx(0.81, abs=0.04)


@pytest.mark.parametrize('near', [0.4, 0.3, 0.15])
def test_pale_real_zone_found_by_warmth(near):
    found = brake_zone.zone_edges(real_floor(near), WARM)
    assert found[0] == pytest.approx(near, abs=0.02)
    assert found[1] == pytest.approx(near + 0.36, abs=0.04)
    # Ближний край под камерой, остаётся только дальний.
    assert brake_zone.zone_edges(real_floor(-0.1), WARM) == (None, pytest.approx(0.26, abs=0.02))


@pytest.mark.parametrize('gain, blue', [(1.0, 0.85), (1.0, 1.15), (0.6, 0.9), (1.3, 1.1)])
def test_warmth_does_not_depend_on_light(gain, blue):
    for near in (0.4, 0.2, -0.1):
        seen = brake_zone.zone_edges(light(real_floor(near), gain, blue), WARM)
        assert seen == brake_zone.zone_edges(real_floor(near), WARM)
        assert seen != (None, None)


def test_hsv_thresholds_lose_pale_zone_when_white_balance_shifts():
    # Пороги HSV подобраны под бледный фон. При обычном свете зона находится, при синеватом
    # теряется, а при желтоватом за неё сходит серый блик на асфальте.
    hsv = brake_zone.BrakeConfig(zone_lower=(8, 35, 30), camera_pitch=0.12, camera_height=0.093)
    assert brake_zone.zone_edges(real_floor(0.3), hsv)[0] == pytest.approx(0.3, abs=0.02)
    assert brake_zone.zone_edges(light(real_floor(0.3), blue=1.15), hsv) == (None, None)
    glare = real_floor(3.0, glare=(0.2, 0.5, (100, 8, 110)))
    assert brake_zone.zone_edges(light(glare, blue=0.85), hsv) != (None, None)
    for blue in (0.85, 1.0, 1.15):
        assert brake_zone.zone_edges(light(glare, blue=blue), WARM) == (None, None)


def test_warm_floor_without_zone_is_not_the_zone():
    # Зона разгона и асфальт, а зоны торможения в кадре нет.
    assert brake_zone.zone_edges(real_floor(3.0), WARM) == (None, None)
    assert brake_zone.zone_edges(real_floor(-0.5), WARM) == (None, None)
    # Пол плавно теплеет вдаль (блик у горизонта) или холодеет вдаль (блик у самого робота).
    far_glare = real_floor(3.0, paint=lambda d: (87, int(60 - 50 * min(d, 0.8) / 0.8), 125))
    assert brake_zone.zone_edges(far_glare, WARM) == (None, None)
    near_glare = real_floor(-0.5, paint=lambda d: (106, int(20 + 180 * min(d, 0.3) / 0.3), 100))
    assert brake_zone.zone_edges(near_glare, WARM) == (None, None)
    # Жёлтая лента поперёк дороги, а потом коричневая полоса без жёлтых полосок (неровность).
    assert brake_zone.zone_edges(real_floor(3.0, spot=(0.30, 0.34)), WARM) == (None, None)
    plank = floor_image(0.3, stripes=False, colors=REAL, cfg=WARM)
    assert brake_zone.zone_edges(plank, WARM) == (None, None)
    # Если полоски не проверять (stripe_step = 0), она сошла бы за зону.
    no_stripes = brake_zone.BrakeConfig(warm_contrast=0.2, camera_pitch=0.12, camera_height=0.093)
    assert brake_zone.zone_edges(plank, no_stripes)[0] == pytest.approx(0.3, abs=0.02)


def test_default_config_uses_hsv_thresholds():
    # При warm_contrast = 0 кадр разбирается по порогам HSV.
    assert CFG.warm_contrast == 0 and CFG.stripe_step == 0
    image = floor_image(0.3)
    core, maybe, _ = brake_zone.zone_rows(image, CFG)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    grid = brake_zone.ground_grid(image.shape, CFG)
    warm = cv2.inRange(hsv[grid[1], grid[2]], np.array(CFG.zone_lower, np.uint8),
                       np.array(CFG.zone_upper, np.uint8)) > 0
    assert np.array_equal(core, warm.mean(axis=1) >= CFG.row_fraction)


def test_rest_uses_nearest_visible_edge():
    # Ось колёс на camera_x позади камеры, а середина зоны в 0.18 м за ближним краем.
    assert brake_zone.rest_to_center(0.30, 0.66, CFG) == pytest.approx(0.30 + 0.06 + 0.18)
    assert brake_zone.rest_to_center(None, 0.30, CFG) == pytest.approx(0.30 + 0.06 - 0.18)
    assert brake_zone.rest_to_center(0.9, None, CFG) is None
    assert brake_zone.rest_to_center(None, None, CFG) is None


def test_bad_config_rejected():
    with pytest.raises(ValueError):
        brake_zone.BrakeConfig(zone_depth=0.0).validate()
    with pytest.raises(ValueError):
        brake_zone.BrakeConfig(zone_lower=(8, 60)).validate()
    with pytest.raises(ValueError):
        brake_zone.BrakeConfig(min_distance=0.95, max_distance=1.0).validate()
    with pytest.raises(ValueError):
        brake_zone.BrakeConfig(warm_contrast=-0.1).validate()
    with pytest.raises(ValueError):
        brake_zone.BrakeConfig(stripe_step=-0.063).validate()


MISSION = mission.MissionConfig(runup_speed=0.28, brake_distance=2.72, stop_margin=0.09)
ZONE_NEAR = 2.54  # путь оси от старта до ближнего края зоны


def run_to_stop(odom_scale, start_shift=0.0, brake_cfg=CFG, image=True, floor=floor_image):
    """Проехать разгон с ошибкой одометрии и вернуть настоящий путь оси до команды стоп."""
    m = mission.Mission(MISSION, brake_cfg=brake_cfg)
    m.on_odom(0.0, 0.0, 0.0, 0.0)
    for _ in range(3):
        m.on_light('green')
    true, now = start_shift, 0.0
    while m.state == mission.RUNUP and true < 4.0:
        true += 0.28 / 15
        now += 1 / 15
        m.on_odom(now, (true - start_shift) * odom_scale, 0.0, 0.28 * odom_scale)
        frame = floor(ZONE_NEAR - true - CFG.camera_x) if image else None
        m.step(mission.Observation(now=now, speed=0.28 * odom_scale, lane_linear=0.2,
                                   image=frame, image_stamp=now))
    return true, m


@pytest.mark.parametrize('scale', [0.9, 0.95, 1.0, 1.05, 1.1])
@pytest.mark.parametrize('shift', [-0.05, 0.05])
def test_camera_fixes_odometry_scale_and_start_shift(scale, shift):
    true, m = run_to_stop(scale, shift)
    assert m.state == mission.BRAKE_STOP
    assert m.brake_frames > 5
    # Стоп подаётся за тормозной путь до середины зоны, а она в 2.72 м от старта.
    assert true == pytest.approx(2.72 - 0.09 * min(1.0, scale ** 2), abs=0.03)


@pytest.mark.parametrize('scale, blue', [(0.9, 0.85), (1.0, 1.0), (1.1, 1.15)])
def test_camera_fixes_odometry_on_real_zone_in_any_light(scale, blue):
    true, m = run_to_stop(scale, brake_cfg=WARM, floor=lambda near: light(real_floor(near),
                                                                          blue=blue))
    assert m.brake_frames > 5
    assert true == pytest.approx(2.72 - 0.09 * min(1.0, scale ** 2), abs=0.03)


def test_odometry_alone_misses_by_scale_error():
    true, m = run_to_stop(0.9, image=False)
    assert m.brake_frames == 0
    assert true == pytest.approx((2.72 - 0.09 * 0.81) / 0.9, abs=0.02)


def test_camera_can_be_switched_off():
    true, m = run_to_stop(0.9, brake_cfg=brake_zone.BrakeConfig(use_camera=False))
    assert m.brake_frames == 0
    assert true == pytest.approx((2.72 - 0.09 * 0.81) / 0.9, abs=0.02)


def test_estimate_far_from_odometry_is_rejected():
    # Полоса похожа на зону, но лежит на 0.6 м раньше: по одометрии зоны там быть не может.
    m = mission.Mission(MISSION, brake_cfg=CFG)
    m.on_odom(0.0, 0.0, 0.0, 0.0)
    for _ in range(3):
        m.on_light('green')
    m.on_odom(1.0, 1.6, 0.0, 0.28)
    m.step(mission.Observation(now=1.0, speed=0.28, lane_linear=0.2,
                               image=floor_image(0.3), image_stamp=1.0))
    assert m.brake_frames == 0
    assert m.brake_target == 2.72


def test_stop_path_shrinks_with_speed():
    m = mission.Mission(MISSION)
    assert m.stop_path(0.28) == pytest.approx(0.09)
    assert m.stop_path(0.4) == pytest.approx(0.09)
    assert m.stop_path(0.1) == pytest.approx(0.09 * (0.1 / 0.28) ** 2)


def test_frame_lag_moves_target_closer():
    m = mission.Mission(MISSION, brake_cfg=CFG)
    m.on_odom(0.0, 0.0, 0.0, 0.0)
    for _ in range(3):
        m.on_light('green')
    m.on_odom(1.0, 2.2, 0.0, 0.28)
    # Кадр снят 0.1 с назад, и за это время робот проехал 0.028 м.
    m.step(mission.Observation(now=1.0, speed=0.28, lane_linear=0.2,
                               image=floor_image(0.3), image_stamp=0.9))
    assert m.brake_target == pytest.approx(2.2 + 0.3 + 0.06 + 0.18 - 0.028, abs=0.015)
