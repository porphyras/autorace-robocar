"""Финиш по камере: клетчатая полоса поперёк дороги и цвет зоны за ней."""

from dataclasses import dataclass
import math

import cv2
import numpy as np
LATERAL_STEP = 0.01


@dataclass(frozen=True)
class FinishLineConfig:
    """Параметры поиска финиша."""

    # Где стоит камера: вынос от оси колёс и высота над полом (м), наклон вниз и угол обзора (рад).
    camera_x: float = 0.06
    camera_height: float = 0.103
    camera_pitch: float = 0.20
    camera_hfov: float = 2.0071286
    # Финишный створ — середина клетчатой полосы. Белые клетки светлее середины между самым
    # тёмным и самым светлым местом своей строки, так порог подстраивается под свет в комнате.
    # Ещё они не темнее white_min_value и не насыщеннее white_max_saturation. Разница светлого и
    # тёмного на строке с клетками — от min_contrast.
    white_min_value: int = 90
    white_max_saturation: int = 140
    min_contrast: int = 40
    # Где искать: дальность по полу от камеры (от и до) и полуширина поперёк дороги, м.
    checker_near: float = 0.06
    checker_far: float = 0.40
    checker_half_width: float = 0.16
    # Робот может подъехать под углом, поэтому пробуем checker_angles наклонов строки, рад.
    checker_max_angle: float = 0.24
    checker_angles: int = 5
    # Сколько раз на строке с клетками сменяются белое и тёмное и какая доля белого допустима.
    min_transitions: int = 4
    white_fraction: tuple = (0.2, 0.8)
    # Ширина клетки поперёк дороги, м. Крайние отрезки строки обрезаны просмотром, а все
    # внутренние должны быть такой ширины. У бликов, складок и надписей так не выходит.
    square_width: tuple = (0.03, 0.08)
    # Через столько метров вдоль дороги идёт второй ряд клеток, узор в нём наоборот. Корреляция
    # этих двух строк должна быть не больше -min_anticorrelation.
    square_length: tuple = (0.02, 0.08)
    min_anticorrelation: float = 0.5
    # Цвет зоны разгона сразу за створом, HSV. В симуляторе она бирюзовая, на трассе тёмно-зелёная.
    zone_lower: tuple = (78, 100, 60)
    zone_upper: tuple = (98, 255, 255)
    # Низ кадра посередине — это пол в 6-9 см перед камерой.
    roi_top: float = 0.83
    roi_left: float = 0.3
    roi_right: float = 0.7
    zone_fraction: float = 0.6


def zone_fraction(image, cfg):
    """Какая доля низа кадра (BGR) посередине окрашена в цвет зоны разгона."""
    height, width = image.shape[:2]
    roi = image[int(cfg.roi_top * height):, int(cfg.roi_left * width):int(cfg.roi_right * width)]
    if roi.size == 0:
        return 0.0
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(cfg.zone_lower, np.uint8),
                       np.array(cfg.zone_upper, np.uint8))
    return float(np.count_nonzero(mask)) / mask.size


def checker_grid(shape, cfg, step=0.005, lateral_step=LATERAL_STEP):
    """Найти на кадре точки пола для поиска клеток: дальности, строки, столбцы, видимость."""
    # Оси массивов: наклон строки, дальность, место поперёк дороги. Точки строки с наклоном a
    # лежат на линии вперёд = d + поперёк * tan(a).
    height, width = shape[:2]
    f = width / 2 / math.tan(cfg.camera_hfov / 2)
    dist = np.arange(cfg.checker_near, cfg.checker_far + 1e-9, step)
    lat = np.arange(-cfg.checker_half_width, cfg.checker_half_width + 1e-9, lateral_step)
    angles = np.linspace(-cfg.checker_max_angle, cfg.checker_max_angle, cfg.checker_angles) \
        if cfg.checker_angles > 1 else np.zeros(1)
    a, d, la = np.meshgrid(angles, dist, lat, indexing='ij')
    fwd = d + la * np.tan(a)
    c, s = math.cos(cfg.camera_pitch), math.sin(cfg.camera_pitch)
    depth = c * fwd + s * cfg.camera_height
    ok = depth > 1e-3
    depth = np.where(ok, depth, 1.0)
    u = width / 2 + f * la / depth
    v = height / 2 + f * (c * cfg.camera_height - s * fwd) / depth
    cols, rows = np.floor(u).astype(int), np.floor(v).astype(int)
    seen = ok & (fwd > 0) & (cols >= 0) & (cols < width) & (rows >= 0) & (rows < height)
    return dist, np.clip(rows, 0, height - 1), np.clip(cols, 0, width - 1), seen


def white_mask(bgr, cfg):
    """Светлые бледные пиксели по постоянным порогам, без сравнения со строкой."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return (hsv[..., 1] <= cfg.white_max_saturation) & (hsv[..., 2] >= cfg.white_min_value)


def checker_white(image, cfg, grid):
    """Отметить точки сетки, которые светлее середины своей строки: это белые клетки."""
    _, rows, cols, seen = grid
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    v = hsv[..., 2][rows, cols].astype(np.int16)
    s = hsv[..., 1][rows, cols]
    low = np.where(seen, v, 255).min(axis=2, keepdims=True)
    high = np.where(seen, v, 0).max(axis=2, keepdims=True)
    return seen & (2 * v > low + high) & (high - low >= cfg.min_contrast) \
        & (v >= cfg.white_min_value) & (s <= cfg.white_max_saturation)


def even_runs(white, seen, cfg):
    """Проверить, что все внутренние отрезки строки шириной с клетку и их хотя бы три."""
    values = white[seen].astype(np.int8)
    edges = np.flatnonzero(np.diff(values)) + 1
    widths = np.diff(edges) * LATERAL_STEP
    lo, hi = cfg.square_width
    return len(widths) >= 3 and bool(np.all((widths >= lo - 1e-9) & (widths <= hi + 1e-9)))


def checker_distance(image, cfg, grid=None):
    """Расстояние по полу от камеры до ближнего края клетчатой полосы, м, или None."""
    grid = grid if grid is not None else checker_grid(image.shape, cfg)
    dist, _, _, seen = grid
    white = checker_white(image, cfg, grid)
    step = dist[1] - dist[0] if len(dist) > 1 else 1.0
    lo = max(1, int(round(cfg.square_length[0] / step)))
    hi = max(lo, int(round(cfg.square_length[1] / step)))
    # У края кадра строка видна не целиком, поэтому доли считаем по видимой части.
    count = seen.sum(axis=2)
    both = seen[..., 1:] & seen[..., :-1]
    flips = np.count_nonzero((white[..., 1:] != white[..., :-1]) & both, axis=2)
    share = white.sum(axis=2) / np.maximum(count, 1)
    rows_ok = (count >= 0.7 * seen.shape[2]) & (flips >= cfg.min_transitions) \
        & (share >= cfg.white_fraction[0]) & (share <= cfg.white_fraction[1])
    for k, i in zip(*np.nonzero(rows_ok)):
        rows_ok[k, i] = even_runs(white[k, i], seen[k, i], cfg)
    sign = np.where(seen, np.where(white, 1.0, -1.0), 0.0)
    best = None
    for k in range(white.shape[0]):
        for i in np.flatnonzero(rows_ok[k]):
            if best is not None and dist[i] >= best:
                break
            if i == 0 or rows_ok[k, i - 1]:
                continue  # не первая строка полосы или её край обрезан просмотром
            j = np.arange(i + lo, min(i + hi, len(dist) - 1) + 1)
            j = j[rows_ok[k, j]]
            if len(j) and (sign[k, j] @ sign[k, i]).min() / count[k, i] \
                    <= -cfg.min_anticorrelation:
                best = float(dist[i])
                break
    return best
