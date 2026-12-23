"""Светофор: ищет лампу и верит зелёному, если там же до него горел красный или жёлтый."""

from dataclasses import dataclass
import math

import cv2
import numpy as np

COLORS = ('red', 'yellow', 'green')
# Размеры пятна заданы для кадра 640x480, для другого пересчитываются.
BASE_WIDTH = 640
BASE_HEIGHT = 480


@dataclass(frozen=True)
class LightConfig:
    # Где искать лампу, в долях кадра: левый край, верх, правый край, низ. Светофор может стоять
    # с любой стороны от старта, поэтому ширина полная. Лампа выше камеры, и низ стоит у
    # горизонта, иначе далёкая жёлтая лента сойдёт за лампу.
    roi: tuple = (0.0, 0.0, 1.0, 0.42)
    # Лампа — это яркое пятно своего цвета, а в центре почти белое (ярче core_value), потому
    # что пересвечено. min_value взят с запасом на тёмный кадр. Синие стены и большие окна
    # отсекаются по цвету и размеру.
    min_value: int = 140
    min_saturation: int = 90
    core_value: int = 235
    red_hue: tuple = (0, 8, 170, 179)
    yellow_hue: tuple = (18, 35)
    # При холодном балансе белого зелёный светодиод выглядит бирюзовым.
    green_hue: tuple = (50, 95)
    # Какая доля пятна должна быть одного цвета.
    min_color_fraction: float = 0.4
    # Площадь пятна в пикселях кадра 640x480, заполнение рамки и отношение её сторон.
    min_area: float = 6.0
    max_area: float = 400.0
    min_fill: float = 0.45
    max_aspect: float = 2.2
    # Ехать на зелёный, только если в этом же месте до него горел красный или жёлтый.
    # False — на любое зелёное пятно, для отладки.
    require_cycle: bool = True
    # Какой яркости должна быть самая яркая точка лампы. Отсекает корпус светофора, если он сам
    # красный. 0 — не проверять.
    min_peak: float = 0.0
    # Сколько кадров должен быть виден красный или жёлтый, чтобы его засчитать.
    arm_frames: int = 3
    # Насколько далеко зелёный может быть от красного, в диаметрах лампы. У вертикального
    # светофора он на две лампы ниже, а мелкие светодиоды стоят редко. min_shift — нижняя
    # граница этого допуска в пикселях кадра шириной 640.
    same_place: float = 6.0
    min_shift: float = 16.0
    # Сколько секунд помнить красный или жёлтый после того, как он погас.
    memory: float = 20.0
    # Сколько кадров подряд лампа может пропасть, чтобы зелёный не сбросился (мерцание).
    max_gap: int = 1

    def validate(self):
        left, top, right, bottom = self.roi
        if len(self.roi) != 4 or not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
            raise ValueError('roi светофора: [левый, верх, правый, низ] в долях кадра')
        for hue in (self.red_hue, self.yellow_hue, self.green_hue):
            if not hue or len(hue) % 2 or not all(0 <= h <= 179 for h in hue):
                raise ValueError('диапазоны тона задаются парами в 0..179')
        if not all(0 <= v <= 255 for v in (self.min_value, self.min_saturation,
                                           self.core_value, self.min_peak)):
            raise ValueError('min_value, min_saturation, core_value и min_peak в 0..255')
        if not 0 < self.min_color_fraction <= 1 or not 0 < self.min_fill <= 1:
            raise ValueError('min_color_fraction и min_fill в (0, 1]')
        if not 0 < self.min_area < self.max_area or self.max_aspect < 1:
            raise ValueError('нужно 0 < min_area < max_area и max_aspect >= 1')
        if self.arm_frames < 1 or self.max_gap < 0:
            raise ValueError('arm_frames >= 1, max_gap >= 0')
        values = (self.same_place, self.min_shift, self.memory)
        if not all(math.isfinite(v) and v > 0 for v in values):
            raise ValueError('same_place, min_shift и memory должны быть > 0')


@dataclass
class Lamp:
    """Горящая лампа в кадре: цвет, центр и размер в пикселях кадра."""

    color: str
    x: float
    y: float
    size: float
    area: int


def hue_mask(h, ranges):
    mask = np.zeros(h.shape, bool)
    for lo, hi in zip(ranges[::2], ranges[1::2]):
        mask |= (h >= lo) & (h <= hi)
    return mask


def roi_box(width, height, cfg):
    """Область поиска в пикселях: (x0, y0, x1, y1)."""
    left, top, right, bottom = cfg.roi
    return (int(left * width), int(top * height),
            max(int(left * width) + 1, int(math.ceil(right * width))),
            max(int(top * height) + 1, int(math.ceil(bottom * height))))


def find_lamps(image, cfg, height=None):
    """Найти лампы в кадре BGR. Если передан только верх кадра, height — полная высота."""
    rows, width = image.shape[:2]
    height = rows if height is None else height
    x0, y0, x1, y1 = roi_box(width, height, cfg)
    part = image[y0:min(y1, rows), x0:x1]
    if part.size == 0:
        return []
    scale = width * height / (BASE_WIDTH * BASE_HEIGHT)
    hsv = cv2.cvtColor(part, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    colored = (s >= cfg.min_saturation) & (v >= cfg.min_value)
    masks = {name: colored & hue_mask(h, getattr(cfg, name + '_hue')) for name in COLORS}
    spot = masks['red'] | masks['yellow'] | masks['green'] | (v >= cfg.core_value)
    spot = spot.astype(np.uint8)
    count, labels, stats, centers = cv2.connectedComponentsWithStats(spot, connectivity=8)
    lamps = []
    for i in range(1, count):
        bx, by, bw, bh, area = stats[i]
        if not cfg.min_area * scale <= area <= cfg.max_area * scale:
            continue
        if area < cfg.min_fill * bw * bh or max(bw, bh) > cfg.max_aspect * min(bw, bh):
            continue
        blob = labels[by:by + bh, bx:bx + bw] == i
        if v[by:by + bh, bx:bx + bw][blob].max() < cfg.min_peak:
            continue
        votes = {name: int(np.count_nonzero(m[by:by + bh, bx:bx + bw] & blob))
                 for name, m in masks.items()}
        color = max(votes, key=votes.get)
        if votes[color] < cfg.min_color_fraction * area:
            continue
        lamps.append(Lamp(color, float(centers[i][0] + x0), float(centers[i][1] + y0),
                          float(max(bw, bh)), int(area)))
    return lamps


class LightTracker:
    """Сигнал светофора по кадрам: 'red', 'yellow', проверенный 'green' или None."""

    def __init__(self, cfg):
        self.cfg = cfg
        # Где горел красный или жёлтый: [x, y, размер, сколько кадров, когда видели последний раз].
        self.spots = []
        self.gap = None
        self.note = ''

    def near(self, lamp, spot, width):
        limit = max(self.cfg.same_place * max(lamp.size, spot[2]),
                    self.cfg.min_shift * width / BASE_WIDTH)
        return math.hypot(lamp.x - spot[0], lamp.y - spot[1]) <= limit

    def update(self, lamps, now, width=BASE_WIDTH):
        """Учесть лампы нового кадра (now — его время, с) и вернуть сигнал."""
        cfg = self.cfg
        self.spots = [s for s in self.spots if now - s[4] <= cfg.memory]
        stop = sorted((lamp for lamp in lamps if lamp.color != 'green'),
                      key=lambda lamp: -lamp.area)
        for lamp in stop:
            spot = next((s for s in self.spots if self.near(lamp, s, width)), None)
            if spot is None:
                self.spots.append([lamp.x, lamp.y, lamp.size, 1, now])
            else:
                # Красная и жёлтая лампы горят по очереди в соседних местах. Точку усредняем,
                # а размер берём наибольший.
                spot[0] += 0.2 * (lamp.x - spot[0])
                spot[1] += 0.2 * (lamp.y - spot[1])
                spot[2] = max(spot[2], lamp.size)
                spot[3] += 1
                spot[4] = now
        armed = [s for s in self.spots if s[3] >= cfg.arm_frames]
        greens = [lamp for lamp in lamps if lamp.color == 'green']
        good = []
        for lamp in greens:
            if not cfg.require_cycle or any(self.near(lamp, s, width) for s in armed):
                # Если рядом всё ещё горит красный или жёлтый, зелёному не верим.
                if not any(self.near(lamp, [r.x, r.y, r.size], width) for r in stop):
                    good.append(lamp)
        if good:
            self.gap = 0
            self.note = ''
            return 'green'
        if greens:
            self.note = f'зелёный без красного/жёлтого в этом месте: {len(greens)}'
        if not lamps and self.gap is not None and self.gap < cfg.max_gap:
            # Лампа мигнула или кадр её пропустил, поэтому держим зелёный ещё max_gap кадров.
            self.gap += 1
            return 'green'
        self.gap = None
        return stop[0].color if stop else None
