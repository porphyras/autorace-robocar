"""Поиск зоны торможения на кадре: расстояния по полу до её ближнего и дальнего краёв."""

from dataclasses import dataclass
import math

import cv2
import numpy as np


@dataclass(frozen=True)
class BrakeConfig:
    # False — останавливаться только по одометрии (brake_distance).
    use_camera: bool = True
    # Где стоит камера: вынос от оси колёс и высота над полом (м), наклон вниз и угол обзора (рад).
    camera_x: float = 0.06
    camera_height: float = 0.103
    camera_pitch: float = 0.20
    camera_hfov: float = 2.0071286
    # Цвет зоны в HSV. Это коричневая полоса поперёк дороги с жёлтыми полосками, тона тёплые.
    # Зелёная зона разгона перед ней и асфальт за ней холодные.
    zone_lower: tuple = (8, 60, 30)
    zone_upper: tuple = (40, 255, 255)
    # Блик на глянцевом полу делает зону ярче (от glare_value) и бледнее, а тон почти не меняет.
    # Если насыщенность меньше glare_gray, тон уже не проверяем. Ряды под бликом продолжают
    # зону, но без тёплых рядов зоной не считаются.
    glare_value: int = 150
    glare_gray: int = 15
    # Другой способ найти зону — по теплоте цвета ln(R / B). Ряд относится к зоне, если он теплее
    # пола до и после неё хотя бы на warm_contrast. От яркости и баланса белого это не зависит.
    # Пороги HSV на настоящей трассе не помогают: фон зоны бледный и похож на блик на асфальте.
    # 0 — искать по порогам HSV.
    warm_contrast: float = 0.0
    # Шаг жёлтых полосок в зоне, м (на трассе 0.063). При поиске по теплоте проверяем, что их
    # видно столько, сколько помещается в видимой части зоны. 0 — не проверять.
    stripe_step: float = 0.0
    # Где искать зону на полу перед камерой: полуширина, дальность от и до, шаг рядов, м.
    half_width: float = 0.10
    min_distance: float = 0.07
    max_distance: float = 1.0
    step: float = 0.01
    # Ряд относится к зоне, если тёплых точек в нём не меньше этой доли.
    row_fraction: float = 0.5
    # Глубина зоны по регламенту, м. Когда видны оба края, расстояние между ними может отличаться
    # от неё не больше чем на depth_tolerance.
    zone_depth: float = 0.36
    depth_tolerance: float = 0.08
    # Блик может разбить зону на куски. Они считаются одной зоной, если тёплых и засвеченных
    # рядов в ней не меньше доли min_fill, а именно тёплых — хотя бы min_core м. Если виден
    # только один край, зона должна быть не короче min_band м.
    min_fill: float = 0.6
    min_core: float = 0.04
    min_band: float = 0.08
    # Край дальше этого не используем: там один пиксель — уже несколько сантиметров.
    max_edge_distance: float = 0.7
    # Зону ищем, когда по одометрии до её середины осталось меньше search_distance м. Точка
    # остановки по кадру может разойтись с одометрией не больше чем на max_correction м.
    search_distance: float = 1.2
    max_correction: float = 0.45
    # По скольким последним оценкам берётся медиана точки остановки.
    median_frames: int = 3
    # Какое запаздывание кадра учитываем самое большее, с.
    max_lag: float = 0.3

    def validate(self):
        positive = (self.camera_height, self.camera_hfov, self.half_width, self.min_distance,
                    self.step, self.min_band, self.zone_depth, self.depth_tolerance,
                    self.max_edge_distance, self.search_distance, self.max_correction)
        if not all(math.isfinite(v) and v > 0 for v in positive):
            raise ValueError('геометрия зоны торможения должна быть положительной')
        if not self.min_distance + self.min_band < self.max_distance:
            raise ValueError('нужно min_distance + min_band < max_distance')
        if not 0 < self.row_fraction <= 1:
            raise ValueError('row_fraction вне (0, 1]')
        if len(self.zone_lower) != 3 or len(self.zone_upper) != 3:
            raise ValueError('zone_lower и zone_upper — тройки HSV')
        if not 0 < self.min_fill <= 1:
            raise ValueError('min_fill вне (0, 1]')
        if self.median_frames < 1 or self.max_lag < 0 or self.min_core < 0:
            raise ValueError('median_frames >= 1, max_lag и min_core >= 0')
        if not (math.isfinite(self.warm_contrast) and self.warm_contrast >= 0
                and math.isfinite(self.stripe_step) and self.stripe_step >= 0):
            raise ValueError('warm_contrast и stripe_step >= 0')


def ground_grid(shape, cfg, lateral_points=21):
    """Найти на кадре точки пола: дальности от камеры, строки, столбцы и видимость."""
    height, width = shape[:2]
    f = width / 2 / math.tan(cfg.camera_hfov / 2)
    dist = np.arange(cfg.min_distance, cfg.max_distance + 1e-9, cfg.step)
    lat = np.linspace(-cfg.half_width, cfg.half_width, lateral_points)
    d, la = np.meshgrid(dist, lat, indexing='ij')
    c, s = math.cos(cfg.camera_pitch), math.sin(cfg.camera_pitch)
    depth = c * d + s * cfg.camera_height
    u = width / 2 + f * la / depth
    v = height / 2 + f * (c * cfg.camera_height - s * d) / depth
    cols, rows = np.floor(u).astype(int), np.floor(v).astype(int)
    seen = (cols >= 0) & (cols < width) & (rows >= 0) & (rows < height)
    return dist, np.clip(rows, 0, height - 1), np.clip(cols, 0, width - 1), seen


def warm_rows(image, cfg, grid):
    """Найти ряды, которые теплее пола до и после них хотя бы на warm_contrast."""
    dist, rows, cols, seen = grid
    pixels = image[rows, cols].astype(np.float32)
    warmth = np.log((pixels[..., 2] + 1.0) / (pixels[..., 0] + 1.0))
    # Теплота ряда — уровень, до которого дотягивает доля row_fraction его точек.
    warmth = np.quantile(warmth, 1.0 - cfg.row_fraction, axis=1)
    full = seen.all(axis=1)
    cold = float(warmth[full].min()) if full.any() else 0.0
    # Теплота пола без зоны. Окно шире зоны, поэтому всё, что уже него, из профиля пропадает.
    # Перед сеткой пол считаем холодным, ведь зона может начинаться под камерой. За сеткой он
    # такой же, как в её конце, и плавное потепление вдаль (блик) за зону не сойдёт.
    half = int(round((cfg.zone_depth + cfg.depth_tolerance) / cfg.step)) // 2 + 3
    window = 2 * half + 1
    padded = np.r_[np.full(2 * half, -np.inf), np.where(full, warmth, -np.inf),
                   np.full(2 * half, warmth[-1] if full[-1] else -np.inf)]
    lowest = np.lib.stride_tricks.sliding_window_view(padded, window).min(axis=1)
    floor = np.lib.stride_tricks.sliding_window_view(lowest, window).max(axis=1)
    core = full & (warmth - np.maximum(floor, cold) >= cfg.warm_contrast)
    edges = np.flatnonzero(np.diff(np.r_[False, core, False].astype(np.int8)))
    for i, j in zip(edges[::2], edges[1::2]):
        if not zone_like(warmth[i:j], cfg):
            core[i:j] = False
    return core, core, dist


def zone_like(warmth, cfg):
    """Проверить, похожа ли тёплая полоса на зону: ровный фон и жёлтые полоски на нём."""
    # Фон — нижняя четверть значений, полоски теплее него. В ближней и дальней половинах зоны он
    # почти одинаковый. Если пол плавно холодеет вдаль, это блик у самого робота.
    half = max(1, len(warmth) // 2)
    if abs(np.quantile(warmth[:half], 0.25) - np.quantile(warmth[-half:], 0.25)) \
            > cfg.warm_contrast / 2:
        return False
    if cfg.stripe_step <= 0:
        return True
    # Полоски теплее фона на половину warm_contrast. Одна может попасть на край, поэтому
    # требуем на одну меньше, чем помещается. Блик на холодном полу тоже тёплый, но без полосок.
    stripes = warmth >= np.quantile(warmth, 0.25) + cfg.warm_contrast / 2
    count = np.count_nonzero(np.diff(np.r_[False, stripes].astype(np.int8)) > 0)
    return count >= max(1, int(len(warmth) * cfg.step / cfg.stripe_step) - 1)


def zone_rows(image, cfg, grid=None):
    """Отметить ряды пола в зоне и ряды в зоне или под бликом, вернуть их и дальности."""
    grid = grid if grid is not None else ground_grid(image.shape, cfg)
    if cfg.warm_contrast > 0:
        return warm_rows(image, cfg, grid)
    dist, rows, cols, seen = grid
    hsv = cv2.cvtColor(np.ascontiguousarray(image[rows, cols]), cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    hue = (h >= cfg.zone_lower[0]) & (h <= cfg.zone_upper[0])
    warm = cv2.inRange(hsv, np.array(cfg.zone_lower, np.uint8),
                       np.array(cfg.zone_upper, np.uint8)) > 0
    glare = (v >= cfg.glare_value) & (s < cfg.zone_lower[1]) & (hue | (s < cfg.glare_gray))
    full = seen.all(axis=1)
    core = full & (warm.mean(axis=1) >= cfg.row_fraction)
    maybe = full & ((warm | glare).mean(axis=1) >= cfg.row_fraction)
    return core, maybe, dist


def zone_edges(image, cfg, grid=None):
    """Расстояния от камеры до ближнего и дальнего краёв зоны, м; None — край не виден."""
    core, maybe, dist = zone_rows(image, cfg, grid)
    n = len(maybe)
    edges = np.flatnonzero(np.diff(np.r_[False, maybe, False].astype(np.int8)))
    starts, ends = edges[::2], edges[1::2]
    reach = int(round((cfg.zone_depth + cfg.depth_tolerance) / cfg.step))
    for i in starts:
        # Зона начинается с этого куска и включает все куски в пределах своей глубины.
        j = int(ends[starts <= i + reach].max())
        length = (j - i) * cfg.step
        if maybe[i:j].mean() < cfg.min_fill or core[i:j].sum() * cfg.step < cfg.min_core:
            continue
        # Если край совпал с границей сетки, мы его не видим: зона уходит под камеру или вдаль.
        near = float(dist[i]) if i > 0 else None
        far = float(dist[j]) if j < n else None
        if near is not None and far is not None:
            if abs(length - cfg.zone_depth) <= cfg.depth_tolerance:
                return near, far
        elif length >= cfg.min_band and length <= cfg.zone_depth + cfg.depth_tolerance:
            return near, far
    return None, None


def rest_to_center(near, far, cfg):
    """Сколько метров оси колёс ехать до середины зоны; None, если близкого края не видно."""
    if near is not None and near <= cfg.max_edge_distance:
        return near + cfg.camera_x + cfg.zone_depth / 2
    if far is not None and far <= cfg.max_edge_distance:
        return far + cfg.camera_x - cfg.zone_depth / 2
    return None
