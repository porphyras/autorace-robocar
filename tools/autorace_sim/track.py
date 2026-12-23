"""Карта трассы из моделей симулятора: где полоса, где ленты, сколько до края."""

from dataclasses import dataclass
import math
import os
import struct

import cv2
import numpy as np

MESH_DIRS = (
    '/ws/install/robot_bringup/share/robot_bringup/worlds/autorace_2026/meshes',
    '/ws/src/my_robot/robot_bringup/worlds/autorace_2026/meshes',
)
WHITE_MESH = 'surface-02.stl'
YELLOW_MESH = 'surface-03.stl'
PARKING_MESH = 'surface-07.stl'
START = (-1.42, -1.74)

# Участки трассы: (имя, x_min, x_max, y_min, y_max). Они пересекаются, берётся первый подходящий.
SECTIONS = (
    ('start_straight', -1.75, 1.50, -2.20, -1.40),
    ('turn_1', 1.50, 2.60, -2.20, -1.00),
    ('bumps', 1.70, 2.60, -1.00, 1.00),
    ('turn_2', 1.45, 2.60, 1.00, 2.20),
    ('zigzag', 0.00, 1.45, 1.20, 2.20),
    ('construction', -1.60, 0.00, 1.30, 2.20),
    ('turn_3', -2.60, -1.60, 1.00, 2.20),
    ('left_straight', -2.60, -1.75, 0.30, 1.00),
    ('turn_4', -2.60, -1.50, -0.45, 0.30),
    ('parking_straight', -1.50, 0.70, -0.40, 0.45),
    ('gate_straight', -1.35, -0.30, -1.20, -0.60),
    ('hairpin_1', -0.30, 1.50, -1.40, 0.45),
    ('hairpin_2', -2.60, -1.35, -2.20, -0.45),
)


def mesh_dir():
    for path in MESH_DIRS:
        if os.path.isdir(path):
            return path
    raise FileNotFoundError('меши трассы не найдены, укажите каталог через --meshes')


def load_stl(path):
    """Прочитать из STL треугольники, которые смотрят вверх: массив (N, 3, 2), м."""
    data = open(path, 'rb').read()
    count = struct.unpack('<I', data[80:84])[0]
    record = np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')])
    facets = np.frombuffer(data[84:84 + count * 50], dtype=record)
    return facets['v'][facets['n'][:, 2] > 0.5][:, :, :2].astype(float)


def section_of(x, y, sections=SECTIONS):
    for name, x0, x1, y0, y1 in sections:
        if x0 <= x < x1 and y0 <= y < y1:
            return name
    return 'other'


@dataclass
class Track:
    """Карта трассы. Разрешены полоса и сами ленты, для каждой клетки известно, далеко ли край."""

    origin: tuple
    res: float
    allowed: np.ndarray
    tape: np.ndarray
    signed: np.ndarray
    sections: tuple = SECTIONS

    def cell(self, x, y):
        return (np.asarray(x, float) - self.origin[0]) / self.res - 0.5, \
               (np.asarray(y, float) - self.origin[1]) / self.res - 0.5

    def margin(self, x, y):
        """Сколько до внешнего края ленты, м. Меньше нуля — уже за лентой."""
        cx, cy = self.cell(x, y)
        h, w = self.signed.shape
        cx, cy = np.clip(cx, 0, w - 1.001), np.clip(cy, 0, h - 1.001)
        ix, iy = np.floor(cx).astype(int), np.floor(cy).astype(int)
        fx, fy = cx - ix, cy - iy
        s = self.signed
        value = (s[iy, ix] * (1 - fx) * (1 - fy) + s[iy, ix + 1] * fx * (1 - fy)
                 + s[iy + 1, ix] * (1 - fx) * fy + s[iy + 1, ix + 1] * fx * fy)
        return value * self.res

    def section(self, x, y):
        return section_of(x, y, self.sections)

    def picture(self, scale=0.25):
        """Вид сверху: полоса серая, ленты белые, остальное чёрное."""
        img = np.zeros(self.allowed.shape + (3,), np.uint8)
        img[self.allowed > 0] = (70, 70, 70)
        img[self.tape > 0] = (255, 255, 255)
        size = (int(img.shape[1] * scale), int(img.shape[0] * scale))
        return cv2.resize(img[::-1], size, interpolation=cv2.INTER_AREA)

    def to_pixel(self, x, y, scale=0.25):
        cx, cy = self.cell(x, y)
        return int(round(float(cx) * scale)), int(round((self.allowed.shape[0] - 1 - float(cy))
                                                        * scale))


def raster(triangles, origin, shape, res):
    mask = np.zeros(shape, np.uint8)
    if len(triangles):
        # shift=4 даёт вершинам точность в 1/16 клетки.
        pts = np.rint((triangles - np.asarray(origin)) / res * 16).astype(np.int32)
        cv2.fillPoly(mask, list(pts), 255, lineType=cv2.LINE_8, shift=4)
    return mask


def components(mask):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    order = sorted(range(1, count), key=lambda i: -stats[i, cv2.CC_STAT_AREA])
    return labels, stats, order


def close_dashes(tape, others, res, width=0.030, max_gap=0.16):
    """Превратить пунктир у парковки в сплошную ленту."""
    result = tape.copy()
    labels, stats, order = components(others)
    solid = tape > 0
    dashes = []
    for i in order:
        pts = cv2.findNonZero((labels == i).astype(np.uint8))
        (cx, cy), (a, b), angle = cv2.minAreaRect(pts)
        long_side, short_side = max(a, b) * res, min(a, b) * res
        if abs(short_side - width) > 0.008 or not 0.04 < long_side < 0.40:
            continue
        theta = math.radians(angle if a >= b else angle + 90.0)
        dashes.append((np.array([cx, cy]), np.array([math.cos(theta), math.sin(theta)]),
                       max(a, b) / 2, i))
    target = solid.copy()
    for _, _, _, i in dashes:
        target |= labels == i
    half = width / res / 2
    h, w = tape.shape
    joined = set()
    for center, axis, reach, i in dashes:
        for sign in (1, -1):
            end = center + sign * axis * reach
            for step in np.arange(3.0, max_gap / res, 1.0):
                x, y = np.rint(end + sign * axis * step).astype(int)
                if not (0 <= x < w and 0 <= y < h):
                    break
                if target[y, x] and labels[y, x] != i:
                    normal = np.array([-axis[1], axis[0]]) * half
                    a0, a1 = end - sign * axis * 2, end + sign * axis * (step + 2)
                    quad = np.array([a0 + normal, a1 + normal, a1 - normal, a0 - normal])
                    cv2.fillConvexPoly(result, np.rint(quad * 16).astype(np.int32), 255,
                                       lineType=cv2.LINE_8, shift=4)
                    joined.add(i)
                    break
    for i in joined:
        result[labels == i] = 255
    return result


def build_track(white, yellow, start=START, res=0.001, bounds=(-2.6, 2.6, -2.35, 2.35),
                extra=None, sections=SECTIONS):
    """Собрать трассу из треугольников белой и жёлтой разметки."""
    # Границами считаются только длинные ленты. Стрелки, стоп-линия и клетки старта не в счёт.
    # extra — где ещё можно ехать, например клетки парковки.
    x0, x1, y0, y1 = bounds
    origin = (x0, y0)
    shape = (int(round((y1 - y0) / res)), int(round((x1 - x0) / res)))
    min_tape = int(1.0 * 0.030 / res ** 2)  # лента длиной от метра
    tape = np.zeros(shape, np.uint8)
    for triangles, dashed in ((white, False), (yellow, True)):
        mask = raster(triangles, origin, shape, res)
        labels, stats, order = components(mask)
        big = [i for i in order if stats[i, cv2.CC_STAT_AREA] >= min_tape]
        solid = (np.isin(labels, big) * 255).astype(np.uint8)
        if dashed:
            solid = close_dashes(solid, cv2.bitwise_and(mask, cv2.bitwise_not(solid)), res)
        tape |= solid
    # Полоса — всё, куда можно попасть от старта, не пересекая ленты.
    free = cv2.bitwise_not(tape)
    sx, sy = int((start[0] - x0) / res), int((start[1] - y0) / res)
    if not free[sy, sx]:
        raise ValueError('точка старта лежит на ленте')
    fill = free.copy()
    cv2.floodFill(fill, None, (sx, sy), 128)
    lane = fill == 128
    if lane[0, 0] or lane[-1, -1]:
        raise ValueError('полоса не замкнута лентами: заливка вышла за трассу')
    # Из лент нужны только те, что граничат с полосой.
    near = cv2.dilate(lane.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    labels, stats, order = components(tape)
    border = np.isin(labels, np.unique(labels[near & (tape > 0)]))
    allowed = lane | border
    if extra is not None and len(extra):
        allowed |= raster(extra, origin, shape, res) > 0
    allowed = allowed.astype(np.uint8)
    inside = cv2.distanceTransform(allowed, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    outside = cv2.distanceTransform(1 - allowed, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    # Расстояние считается между центрами клеток, а край проходит посередине, отсюда 0.5.
    signed = np.where(allowed > 0, inside - 0.5, -(outside - 0.5)).astype(np.float32)
    return Track(origin, res, allowed * 255, (border * 255).astype(np.uint8), signed, sections)


def load_track(meshes=None, allow_parking=False, res=0.001):
    """Загрузить трассу. С allow_parking можно заезжать и в клетки парковки."""
    meshes = meshes or mesh_dir()
    extra = None
    if allow_parking:
        bays = load_stl(os.path.join(meshes, PARKING_MESH))
        lo, hi = bays.reshape(-1, 2).min(0), bays.reshape(-1, 2).max(0)
        # Клетки и проезд от пунктира до них.
        y_in = lo[1] - 0.15
        extra = np.array([[[lo[0], y_in], [hi[0], y_in], [hi[0], hi[1]]],
                          [[lo[0], y_in], [hi[0], hi[1]], [lo[0], hi[1]]]])
    return build_track(load_stl(os.path.join(meshes, WHITE_MESH)),
                       load_stl(os.path.join(meshes, YELLOW_MESH)), res=res, extra=extra)
