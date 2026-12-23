"""Убирает искажения широкоугольного объектива, чтобы кадр был как в симуляторе."""

import cv2
import numpy as np


def rectify_maps(width, height, hfov, lens_f, lens_k):
    """Карты для cv2.remap по модели объектива r = lens_f * (a + lens_k * a^3)."""
    # a — угол луча от оси объектива, рад. lens_f задан в пикселях кадра шириной 640. Центр
    # объектива считаем центром кадра.
    focal = width / (2.0 * np.tan(hfov / 2.0))
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    u, v = np.meshgrid(np.arange(width), np.arange(height))
    x, y = (u - cx) / focal, (v - cy) / focal
    radius = np.hypot(x, y)
    angle = np.arctan(radius)
    scale = lens_f * width / 640.0 * (angle + lens_k * angle ** 3) / np.maximum(radius, 1e-9)
    return (x * scale + cx).astype(np.float32), (y * scale + cy).astype(np.float32)


def rectify(image, maps):
    # Внизу выпрямленного кадра есть строки, которых камера не видит. Там повторяем край.
    return cv2.remap(image, maps[0], maps[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
