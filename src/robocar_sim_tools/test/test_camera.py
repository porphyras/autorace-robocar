import math

import cv2
import numpy as np
from robocar_sim_tools import camera, floor
from robocar_sim_tools.settings import Profile, REAL_HSV


def solid(name, shape=(40, 60)):
    return np.full(shape + (3,), camera.SIM_COLORS[name], np.uint8)


def test_palette_maps_sim_colors_to_real_ones():
    palette = camera.Palette(REAL_HSV)
    for name in camera.SIM_COLORS:
        out = palette.recolor(solid(name))
        hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV)[0, 0].astype(float)
        want = np.array(REAL_HSV[name])
        hue = abs((hsv[0] - want[0] + 90) % 180 - 90)
        # Цвета разбиты на ячейки по 4 уровня, поэтому совпадение не точное.
        assert hue <= 6 and abs(hsv[1] - want[1]) <= 12 and abs(hsv[2] - want[2]) <= 4, name


def test_palette_keeps_objects_and_blends_edges():
    palette = camera.Palette(REAL_HSV)
    # Блок стройки, зелёный короб парковки, красный сигнал светофора.
    for color in ((25, 81, 132), (90, 114, 38), (40, 40, 230)):
        image = np.full((4, 4, 3), color, np.uint8)
        assert np.array_equal(palette.recolor(image), image)
    # Граница белой ленты и асфальта остаётся между их новыми цветами.
    white, asphalt = (np.array(camera.SIM_COLORS[k], float) for k in ('white', 'asphalt'))
    edge = np.full((4, 4, 3), np.rint((white + asphalt) / 2), np.uint8)
    value = cv2.cvtColor(palette.recolor(edge), cv2.COLOR_BGR2HSV)[0, 0, 2]
    assert REAL_HSV['asphalt'][2] + 30 < value < REAL_HSV['white'][2] - 30


def test_palette_without_sky_leaves_it():
    palette = camera.Palette(dict(REAL_HSV, sky=None))
    assert np.array_equal(palette.recolor(solid('sky')), solid('sky'))


def test_far_asphalt_is_not_painted_as_the_wall():
    pipeline = camera.CameraPipeline(Profile(palette=True, palette_spread=(0.0, 0.0, 0.0)),
                                     np.random.default_rng(1))
    image = scene()
    # Дальний асфальт светлее ближнего, по цвету он между асфальтом и небом.
    for row, color in ((205, (100, 93, 86)), (215, (112, 103, 95)), (225, (120, 110, 101))):
        image[row:row + 10] = color
    out = cv2.cvtColor(pipeline.apply(image, (0, 0, 0, 0, 0, 0)), cv2.COLOR_BGR2HSV)
    # Ниже горизонта нет ни одного пикселя цвета стены.
    blue = cv2.inRange(out[200:], (95, 100, 70), (118, 255, 255))
    assert not blue.any()
    assert abs(float(out[207, 320, 1]) - REAL_HSV['asphalt'][1]) < 15
    # Выше горизонта небо стало стеной.
    assert abs(float(out[100, 320, 1]) - REAL_HSV['sky'][1]) < 10
    # Без позы горизонт считается, как будто робот стоит ровно.
    flat = cv2.cvtColor(pipeline.apply(image), cv2.COLOR_BGR2HSV)
    assert not cv2.inRange(flat[200:], (95, 100, 70), (118, 255, 255)).any()
    # На неровности камера наклонилась, горизонт в кадре ниже. Над ним всё равно стена.
    tilted = cv2.cvtColor(pipeline.apply(scene(), (0, 0, 0, 0, -0.1, 0)), cv2.COLOR_BGR2HSV)
    assert abs(float(tilted[190, 320, 1]) - REAL_HSV['sky'][1]) < 10


def test_palette_spread_changes_colors_within_bounds():
    spread = (2.0, 12.0, 10.0)
    palette = camera.Palette(REAL_HSV, spread, np.random.default_rng(3))
    plain = camera.Palette(REAL_HSV)
    moved = [np.abs(palette.real_bgr[k] - plain.real_bgr[k]).max() for k in REAL_HSV]
    assert max(moved) > 2
    value = cv2.cvtColor(palette.recolor(solid('white')), cv2.COLOR_BGR2HSV)[0, 0, 2]
    assert abs(float(value) - REAL_HSV['white'][2]) <= spread[2] + 4


def test_floor_weight_separates_floor_from_sky_and_objects():
    palette = camera.Palette()
    assert palette.floor_weight(solid('asphalt')).min() == 1.0
    assert palette.floor_weight(solid('white')).min() == 1.0
    assert palette.floor_weight(solid('sky')).max() == 0.0
    assert palette.floor_weight(np.full((4, 4, 3), (25, 81, 132), np.uint8)).max() == 0.0


def test_tone_table_brightness_gamma_and_white_balance():
    assert np.array_equal(camera.tone_table()[:, 0, 1], np.arange(256))
    dark = camera.tone_table(brightness=0.5)
    assert dark[200, 0, 0] == 100
    assert camera.tone_table(gamma=2.0)[128, 0, 0] < 70
    # Баланс задан как (R, G, B), а таблица в BGR.
    warm = camera.tone_table(white_balance=(1.2, 1.0, 0.8))
    assert warm[100, 0, 2] == 120 and warm[100, 0, 0] == 80
    assert camera.tone_table(contrast=2.0)[100, 0, 0] < 80


def test_noise_has_requested_level_and_zero_mean():
    noise = camera.Noise(np.random.default_rng(1), 6.0)
    image = np.full((120, 160, 3), 128, np.uint8)
    out = noise.apply(image).astype(float)
    assert abs(out.mean() - 128) < 0.5 and 5.0 < out.std() < 7.0
    assert not np.array_equal(noise.apply(image), noise.apply(image))


def scene():
    """Простой кадр симулятора: асфальт внизу, небо сверху."""
    image = solid('asphalt', (480, 640))
    image[:200] = camera.SIM_COLORS['sky']
    return image


def test_neutral_profile_returns_frame_unchanged():
    pipeline = camera.CameraPipeline(Profile(), np.random.default_rng(1))
    image = scene()
    assert np.array_equal(pipeline.apply(image, (0, 0, 0, 0, 0, 0)), image)


def test_glare_is_fixed_to_the_world_not_to_the_frame():
    cfg = Profile(glare_strength=0.8, glare_patches=0, glare_stripes=0, glare_folds=0)
    pipeline = camera.CameraPipeline(cfg, np.random.default_rng(1))
    # Одно пятно 0.3 x 0.3 м с центром в точке (1.0, 0.0).
    maps = pipeline.maps
    layer = np.zeros(maps.maps.shape[:2], np.float32)
    maps.quad(layer, (1.0, 0.0), 0.3, 0.3, 0.0, 1.0)
    maps.maps[..., 0] = layer * 255
    image = scene()
    cam = pipeline.camera(640, 480)

    def bright(pose):
        out = pipeline.apply(image, pose)
        return out, out[..., 2].astype(int) - image[..., 2] > 60

    corners = np.array([[0.85, -0.15], [1.15, -0.15], [1.15, 0.15], [0.85, 0.15]])
    for pose in ((0.0, 0.0, 0, 0, 0, 0.0), (0.3, 0.1, 0, 0, 0, 0.2), (0.4, -0.2, 0, 0, 0, -0.3)):
        out, lit = bright(pose)
        # В кадре пятно должно быть там, куда попадают его углы с пола.
        to_image = floor.ground_homography(pose, cam)
        uvw = np.column_stack((corners, np.ones(4))) @ to_image.T
        want = np.zeros(lit.shape, np.uint8)
        cv2.fillConvexPoly(want, np.rint(uvw[:, :2] / uvw[:, 2:]).astype(np.int32), 1)
        assert lit.sum() > 50
        assert (lit & (want > 0)).sum() / (lit | (want > 0)).sum() > 0.8
        # На небе блика нет.
        assert np.array_equal(out[:200], image[:200])
    # Робот проехал мимо, пятно осталось позади, и кадр чистый.
    out, lit = bright((1.5, 0.0, 0, 0, 0, 0.0))
    assert not lit.any()


def test_glare_skips_objects_and_respects_heading():
    cfg = Profile(glare_strength=0.8, glare_directional=1.0, glare_direction=0.0)
    pipeline = camera.CameraPipeline(cfg, np.random.default_rng(1))
    pipeline.maps.maps[..., 0] = 255
    image = scene()
    image[300:400, 250:350] = (25, 81, 132)
    out = pipeline.apply(image, (0, 0, 0, 0, 0, 0.0))
    assert np.array_equal(out[300:400, 250:350], image[300:400, 250:350])
    assert out[420, 100, 2] > image[420, 100, 2] + 100
    # Если стоять спиной к окнам, такого блика не видно.
    back = pipeline.apply(image, (0, 0, 0, 0, 0, math.pi))
    assert int(back[420, 100, 2]) - image[420, 100, 2] < 5


def test_ground_homography_matches_camera_geometry():
    cam = floor.Camera(640, 480, 2.0071286, 0.06, 0.103, 0.20)
    focal = 640 / (2 * math.tan(cam.hfov / 2))
    for ahead in (0.3, 0.6, 1.5):
        u, v, w = floor.ground_homography((0, 0, 0, 0, 0, 0), cam) @ np.array(
            [cam.x + ahead, 0.0, 1.0])
        # Точка на полу прямо перед камерой видна посередине кадра. Ниже оси она на угол
        # atan(h / d) минус наклон камеры.
        assert abs(u / w - 319.5) < 1e-6
        assert abs(v / w - (239.5 + focal * math.tan(math.atan2(cam.z, ahead) - 0.20))) < 1e-6
    # Точка слева от робота видна левее центра кадра.
    u, v, w = floor.ground_homography((0, 0, 0, 0, 0, 0), cam) @ np.array([0.6, 0.2, 1.0])
    assert u / w < 300
    # Если робот повернёт влево, точка сдвинется вправо.
    u2, _, w2 = floor.ground_homography((0, 0, 0, 0, 0, 0.3), cam) @ np.array([0.6, 0.2, 1.0])
    assert u2 / w2 > u / w


def test_shade_changes_floor_brightness_smoothly():
    cfg = Profile(shade=0.2)
    pipeline = camera.CameraPipeline(cfg, np.random.default_rng(1))
    image = scene()
    out = pipeline.apply(image, (0, 0, 0, 0, 0, 0.0))
    ratio = out[260:, :, 1].astype(float) / image[260:, :, 1]
    assert ratio.min() > 0.55 and ratio.max() < 1.25 and ratio.std() > 0.01
    assert np.array_equal(out[:190], image[:190])


def test_tilted_camera_sees_floor_point_where_geometry_says():
    back = camera.tilt_homography(640, 480, 2.0071286, 0.08)
    for ahead, side in ((0.3, 0.0), (0.6, 0.2), (1.5, -0.4)):
        places = []
        for pitch in (0.20, 0.12):
            cam = floor.Camera(640, 480, 2.0071286, 0.06, 0.103, pitch)
            u, v, w = floor.ground_homography((0, 0, 0, 0, 0, 0), cam) @ np.array(
                [cam.x + ahead, side, 1.0])
            places.append((u / w, v / w))
        u, v, w = back @ np.array([*places[1], 1.0])
        assert np.allclose((u / w, v / w), places[0], atol=1e-6)
