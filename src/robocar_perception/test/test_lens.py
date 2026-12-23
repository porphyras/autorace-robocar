import math

import cv2
import numpy as np
from robocar_perception.lens import rectify, rectify_maps

HFOV = 2.0071286


def test_pinhole_lens_changes_nothing():
    # a + a^3 / 3 почти равно tan(a), поэтому в середине кадра выпрямлять нечего.
    focal = 640 / (2 * math.tan(HFOV / 2))
    mx, my = rectify_maps(640, 480, HFOV, focal, 1 / 3)
    assert abs(mx[240, 280:360] - np.arange(280, 360)).max() < 0.2
    assert abs(my[200:280, 320] - np.arange(200, 280)).max() < 0.2


def test_bent_line_becomes_straight():
    lens_f, lens_k, focal = 230.5, 0.475, 640 / (2 * math.tan(HFOV / 2))
    # Прямая поперёк дороги, как её видит объектив: концы загнуты вверх.
    x = np.linspace(-1.3, 1.3, 400)
    y = np.full_like(x, 0.5)
    angle = np.arctan(np.hypot(x, y))
    scale = lens_f * (angle + lens_k * angle ** 3) / np.hypot(x, y)
    points = np.c_[x * scale + 319.5, y * scale + 239.5]
    image = np.zeros((480, 640), np.uint8)
    cv2.polylines(image, [np.rint(points).astype(np.int32)], False, 255, 3)
    assert np.ptp(points[:, 1]) > 6
    out = rectify(image, rectify_maps(640, 480, HFOV, lens_f, lens_k))
    rows = [np.nonzero(out[:, c] > 100)[0].mean() for c in range(80, 560, 40)]
    assert np.ptp(rows) < 2 and abs(np.mean(rows) - (0.5 * focal + 239.5)) < 1.5
