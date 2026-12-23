"""Проверка camera_fit: по полоскам от известной камеры он должен найти эту же камеру."""

import camera_fit as cf
import numpy as np

LENS = 230.0, 0.475
PITCH, HEIGHT = 0.12, 0.093


def project(forward, left, f, k, pitch, height):
    depth = np.cos(pitch) * forward + np.sin(pitch) * height
    x = -left / depth
    y = (np.cos(pitch) * height - np.sin(pitch) * forward) / depth
    angle = np.arctan(np.hypot(x, y))
    scale = f * (angle + k * angle ** 3) / np.hypot(x, y)
    return x * scale + cf.CX, y * scale + cf.CY


def stripes_from(first, rng):
    frame = []
    for i in range(4):
        left = np.linspace(-0.2, 0.2, 60)
        edges = []
        for side in (1, -1):
            u, v = project(np.full(60, first + i * cf.STEP + side * cf.THICK / 2), left,
                           *LENS, PITCH, HEIGHT)
            edges.append((u, v + rng.normal(0, 0.3, 60)))
        frame.append((edges[0][0], edges[0][1], edges[1][1], []))
    return frame


def test_projection_is_inverse_of_ground():
    u, v = project(np.array([0.3, 0.8]), np.array([0.2, -0.3]), *LENS, PITCH, HEIGHT)
    forward, left = cf.ground(u, v, *LENS, PITCH, HEIGHT)
    assert np.allclose(forward, [0.3, 0.8], atol=1e-3)
    assert np.allclose(left, [0.2, -0.3], atol=1e-3)


def test_fit_recovers_lens_and_height():
    rng = np.random.default_rng(1)
    points = cf.Stripes([stripes_from(x, rng) for x in np.linspace(0.2, 0.45, 12)])
    (f, k, height), error = points.fit(PITCH, start=(220.0, 0.4, 0.10))
    assert abs(f - LENS[0]) < 4 and abs(k - LENS[1]) < 0.04 and abs(height - HEIGHT) < 0.003
    assert np.median(np.abs(error)) < 0.6
