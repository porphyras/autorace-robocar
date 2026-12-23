"""Картинка, на которой видно, что каждый порог цвета находит в кадре."""

import cv2
import numpy as np
import stack  # noqa: F401  (пути к пакетам стека)

from labels import draw  # noqa: I100
from robocar_perception import finish_line, light, parking_row, stop_line  # noqa: I100


def hue_in(h, ranges):
    mask = np.zeros(h.shape, bool)
    for lo, hi in zip(ranges[::2], ranges[1::2]):
        mask |= (h >= lo) & (h <= hi)
    return mask


def checker_points(image, cfg):
    """Маска точек, которые детектор финиша считает белыми клетками."""
    grid = finish_line.checker_grid(image.shape, cfg)
    white = finish_line.checker_white(image, cfg, grid)
    mask = np.zeros(image.shape[:2], bool)
    mask[grid[1][white], grid[2][white]] = True
    return cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0


def masks(image, cfg):
    """Маски всех порогов: словарь {имя: маска размером с кадр}."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    lane, lc = cfg['lane'], cfg['light']
    lit = (v >= lc.min_value) & (s >= lc.min_saturation)
    # Белое ищется, как в stop_line: оно ярче асфальта. Яркость асфальта — нижняя четверть V
    # в нижней половине кадра.
    gc = cfg['gate']
    white_from = max(gc.white_min_value,
                     np.percentile(v[v.shape[0] // 2:], 25) + gc.white_contrast)
    return {
        'lane_yellow': cv2.inRange(hsv, lane.yellow_lower, lane.yellow_upper) > 0,
        'lane_white': cv2.inRange(hsv, lane.white_lower, lane.white_upper) > 0,
        'light_red': lit & hue_in(h, lc.red_hue),
        'light_yellow': lit & hue_in(h, lc.yellow_hue),
        'light_green': lit & hue_in(h, lc.green_hue),
        'parking_blue': parking_row.blue_mask(image, cfg['parking']) > 0,
        'island_floor': parking_row.light_mask(image, cfg['parking']) > 0,
        'stop_line': (s <= gc.white_max_saturation) & (v >= white_from),
        'boom_red': stop_line.red_mask(image, cfg['gate']),
        'checker_white': checker_points(image, cfg['finish']),
        'finish_zone': cv2.inRange(hsv, np.array(cfg['finish'].zone_lower, np.uint8),
                                   np.array(cfg['finish'].zone_upper, np.uint8)) > 0,
    }


PANELS = (
    ('lane: yellow, white', (('lane_yellow', (0, 220, 255)), ('lane_white', (255, 255, 255))),
     None),
    ('light: lamps in roi', (('light_red', (0, 0, 255)), ('light_yellow', (0, 255, 255)),
                             ('light_green', (0, 255, 0))), 'light'),
    ('parking: blue, light floor', (('island_floor', (150, 150, 150)),
                                    ('parking_blue', (255, 120, 0))), None),
    ('gate: white line, red boom', (('stop_line', (255, 255, 255)), ('boom_red', (0, 0, 255))),
     None),
    ('finish: zone, checker grid white', (('finish_zone', (0, 200, 0)),
                                           ('checker_white', (255, 0, 255))), None),
)


def title(image, text, lines=()):
    for i, line in enumerate((text,) + tuple(lines)):
        y = 16 + 16 * i
        cv2.putText(image, line, (5, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3,
                    cv2.LINE_AA)
        cv2.putText(image, line, (5, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1,
                    cv2.LINE_AA)
    return image


def mosaic(image, cfg, boxes=None, notes=None, lamps=None, width=400):
    """Собрать картинку 3 x 2: кадр с рамками разметки и пять панелей с масками."""
    # notes — подписи панелей по их номерам.
    notes = notes or {}
    found = masks(image, cfg)
    base = (image * 0.35).astype(np.uint8)
    tiles = [draw(image, boxes or {}, thickness=2)]
    for text, layers, extra in PANELS:
        tile = base.copy()
        for name, color in layers:
            tile[found[name]] = color
        if extra == 'light':
            x0, y0, x1, y1 = light.roi_box(image.shape[1], image.shape[0], cfg['light'])
            cv2.rectangle(tile, (x0, y0), (x1 - 1, y1 - 1), (255, 255, 0), 1)
            for lamp in lamps or ():
                cv2.circle(tile, (int(lamp.x), int(lamp.y)), int(lamp.size) + 6,
                           (255, 0, 255), 2)
        tiles.append(tile)
    scale = width / image.shape[1]
    names = ['frame'] + [p[0] for p in PANELS]
    tiles = [title(cv2.resize(t, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA),
                   names[i], notes.get(i, ())) for i, t in enumerate(tiles)]
    return np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])
