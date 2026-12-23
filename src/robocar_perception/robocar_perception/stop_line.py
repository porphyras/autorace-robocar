"""Шлагбаум по камере: стоп-линия поперёк полосы и красные полосы на стреле."""

from dataclasses import dataclass
import math

import cv2
import numpy as np

CLOSED = 'closed'
OPEN = 'open'


@dataclass(frozen=True)
class StopLineConfig:
    """Параметры поиска линии и стрелы."""

    # Где стоит камера: высота над полом (м), наклон вниз и угол обзора (рад).
    camera_height: float = 0.103
    camera_pitch: float = 0.20
    camera_hfov: float = 2.0071286
    # Белая разметка почти без цвета и ярче асфальта на white_contrast, но не темнее
    # white_min_value. Яркость асфальта берём с этого же кадра, поэтому порог следует за светом.
    white_min_value: int = 90
    white_max_saturation: int = 60
    white_contrast: int = 50
    # Стоп-линия идёт поперёк курса (наклон до line_max_angle рад), закрывает почти всю полосу
    # шириной 2 * line_half_width и по толщине как разметка. Надпись «СТОП», продольные
    # ленты и блики так не выглядят.
    line_half_width: float = 0.12
    line_min_fraction: float = 0.7
    line_min_thickness: float = 0.015
    line_max_thickness: float = 0.10
    line_max_distance: float = 0.95
    line_max_angle: float = 0.2
    line_angle_step: float = 0.05
    # Кромки у линии резкие. Пол в line_margin м до и после неё темнее на edge_contrast, а перепад
    # между соседними строками кадра на кромке — не меньше доли edge_sharpness от этой разницы. У
    # блика или отражения окна яркость спадает плавно.
    line_margin: tuple = (0.02, 0.06)
    edge_contrast: int = 40
    edge_sharpness: float = 0.25
    # Линию принимаем, когда confirm_frames кадров показали её в одном месте пути (разброс до
    # confirm_tolerance м), а робот за это время проехал confirm_travel м. Блик от окна или лампы
    # едет вместе с роботом. Два разных блика могут случайно совпасть, поэтому линия должна
    # найтись хотя бы в доле confirm_share кадров, где её могло быть видно.
    confirm_frames: int = 3
    confirm_tolerance: float = 0.04
    confirm_travel: float = 0.08
    confirm_share: float = 0.6
    # Стоп-линия стоит на прямой, поэтому курс за время проверки меняется не больше чем на
    # столько, рад. В повороте поперёк курса ложатся ленты, блики и складки.
    confirm_max_turn: float = 0.12
    # Красный цвет полос и флажка на стреле. Тон задан парами: красный лежит на обоих концах шкалы.
    red_hue: tuple = (0, 8, 170, 179)
    red_min_saturation: int = 100
    red_min_value: int = 60
    # Опущенная стрела висит в 5 см над полом, ниже камеры. Её красное ищем ниже горизонта хотя
    # бы на boom_min_depression рад и не дальше boom_max_bearing рад в сторону от оси.
    boom_min_depression: float = 0.026
    boom_max_bearing: float = 0.6
    # Блоки стройки и люди выше камеры, они пересекают горизонт, а опущенная стрела нет. Поэтому
    # красное, которое без разрыва идёт вниз от tall_rows строк над горизонтом, стрелой не
    # считаем, и ещё tall_spread пикселей рядом с ним.
    tall_rows: int = 2
    tall_spread: int = 2
    # Красное опущенной стрелы шире boom_min_width м и не выше boom_max_height м. Пятна меньше
    # boom_min_blob пикселей отбрасываем: камера шумит на тёмно-коричневом.
    boom_min_width: float = 0.12
    boom_max_height: float = 0.08
    boom_min_blob: int = 4
    # Поднятая стрела (до 0.41 м) видна выше горизонта хотя бы на raised_min_elevation рад и не
    # дальше raised_max_bearing рад от оси. Флажок опущенной так высоко не бывает.
    raised_min_elevation: float = 0.17
    raised_max_bearing: float = 0.7
    # Сколько красных пикселей нужно. Стрела опущена, если внизу их от closed_pixels. Поднята,
    # если внизу не больше open_pixels, а вверху от raised_pixels.
    closed_pixels: int = 30
    open_pixels: int = 3
    raised_pixels: int = 20
    # Если высокий предмет закрыл больше такой доли столбцов, где была стрела, то её просто не
    # видно, и поднятой она не считается.
    hidden_share: float = 0.3
    # Стрелы больше не видно, если от её красного осталось не больше этой доли.
    clear_share: float = 0.3
    # Высота нижней кромки стрелы над полом и расстояние от линии до стрелы, м. По ним считаем
    # дальность до линии, если её саму не видно.
    boom_bottom: float = 0.042
    line_to_boom: float = 0.39
    # Пока видна опущенная стрела, понятно, где должна быть линия. Белое дальше стольких метров от
    # этого места — блик или складка.
    line_boom_tolerance: float = 0.25


def focal(width, cfg):
    return width / 2 / math.tan(cfg.camera_hfov / 2)


def tilts(cfg):
    """Какие наклоны линии к перпендикуляру курса проверяем, рад (0 посередине)."""
    n = int(math.floor(cfg.line_max_angle / cfg.line_angle_step + 1e-9))
    return np.arange(-n, n + 1) * cfg.line_angle_step


def ground_grid(shape, cfg, step=0.01, lateral_points=25):
    """Точки пола на кадре при каждом наклоне: дальности, наклоны, строки, столбцы, видимость."""
    height, width = shape[:2]
    f = focal(width, cfg)
    far = cfg.line_max_distance + cfg.line_max_thickness + cfg.line_margin[1]
    dist = np.arange(0.05, far + 1e-9, step)
    lat = np.linspace(-cfg.line_half_width, cfg.line_half_width, lateral_points)
    angles = tilts(cfg)
    # Линия пересекает ось робота на дальности d. При наклоне a её точка в стороне на lat лежит
    # на d + lat * tan(a) впереди.
    fwd = dist[None, :, None] + lat[None, None, :] * np.tan(angles)[:, None, None]
    la = np.broadcast_to(lat, fwd.shape)
    c, s = math.cos(cfg.camera_pitch), math.sin(cfg.camera_pitch)
    depth = c * fwd + s * cfg.camera_height
    u = width / 2 + f * la / depth
    v = height / 2 + f * (c * cfg.camera_height - s * fwd) / depth
    cols, rows = np.floor(u).astype(int), np.floor(v).astype(int)
    seen = (cols >= 0) & (cols < width) & (rows >= 0) & (rows < height)
    return dist, angles, np.clip(rows, 0, height - 1), np.clip(cols, 0, width - 1), seen


def runs(flags):
    """Отрезки [i, j), где True идут подряд."""
    edges = np.flatnonzero(np.diff(np.r_[0, flags.astype(np.int8), 0]))
    return list(zip(edges[::2], edges[1::2]))


def edge_step(value, inner, outer, cols):
    """Наибольший перепад яркости между соседними строками на кромке, с запасом в строку."""
    lo, hi = np.minimum(inner, outer) - 1, np.maximum(inner, outer) + 1
    rows = lo[None, :] + np.arange(int((hi - lo).max()) + 1)[:, None]
    inside = rows <= hi[None, :]
    profile = value[np.clip(rows, 0, value.shape[0] - 1), cols[None, :]].astype(int)
    steps = np.abs(np.diff(profile, axis=0))
    steps[~inside[1:]] = 0
    return steps.max(axis=0)


def stop_lines(image, cfg, grid=None, hsv=None):
    """Найти стоп-линии, ближние первыми: [(дальность от камеры до ближней кромки, наклон)]."""
    dist, angles, rows, cols, seen = grid if grid is not None else ground_grid(image.shape, cfg)
    if hsv is None:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    value = hsv[..., 2][rows, cols].astype(int)
    sat = hsv[..., 1][rows, cols]
    # Линия занимает мало места, поэтому нижний квартиль яркости пола — это асфальт.
    mid = len(angles) // 2
    level = np.percentile(value[mid][seen[mid]], 25) if seen[mid].any() else 0.0
    white = seen & (sat <= cfg.white_max_saturation) \
        & (value >= max(cfg.white_min_value, level + cfg.white_contrast))
    # Там, где сетка выходит за кадр, линию не ищем.
    full = seen.all(axis=2)
    cover = white.mean(axis=2)
    step = dist[1] - dist[0]
    near = int(round(cfg.line_margin[0] / step))
    far = int(round(cfg.line_margin[1] / step))
    found = []
    for a in range(len(angles)):
        for i, j in runs(full[a] & (cover[a] >= cfg.line_min_fraction)):
            if dist[i] > cfg.line_max_distance + 1e-9:
                break
            thick = (j - i) * step
            if not cfg.line_min_thickness - 1e-9 <= thick <= cfg.line_max_thickness + 1e-9:
                continue
            if i - far < 0 or j - 1 + far >= len(dist) or not full[a, i - far:j + far].all():
                continue
            body = value[a, i:j][white[a, i:j]]
            ground = max(np.median(value[a, i - far:i - near + 1]),
                         np.median(value[a, j - 1 + near:j + far]))
            if np.median(body) - ground < cfg.edge_contrast:
                continue
            # Перепад на обеих кромках сравниваем с полной разницей яркости линии и пола рядом.
            steps = np.minimum(edge_step(hsv[..., 2], rows[a, i], rows[a, i - 1], cols[a, i]),
                               edge_step(hsv[..., 2], rows[a, j - 1], rows[a, j], cols[a, j - 1]))
            if np.median(steps) >= cfg.edge_sharpness * (np.percentile(body, 90) - ground):
                found.append((float(dist[i]), float(angles[a]), float(cover[a, i:j].mean())))
    # Одна линия находится сразу при нескольких соседних наклонах. Оставляем наклон, при котором
    # она закрыта лучше.
    found.sort()
    lines = []
    for d, a, c in found:
        if lines and d - lines[-1][0] <= cfg.line_max_thickness:
            if c > lines[-1][2]:
                lines[-1] = (lines[-1][0], a, c)
            continue
        lines.append((d, a, c))
    return [(d, a) for d, a, _ in lines]


def stop_line_distance(image, cfg, grid=None):
    """Расстояние от камеры до ближней кромки ближней стоп-линии, м, или None."""
    lines = stop_lines(image, cfg, grid)
    return lines[0][0] if lines else None


def red_mask(bgr, cfg, hsv=None):
    if hsv is None:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h = hsv[..., 0]
    hue = np.zeros(h.shape, bool)
    for lo, hi in zip(cfg.red_hue[::2], cfg.red_hue[1::2]):
        hue |= (h >= lo) & (h <= hi)
    return hue & (hsv[..., 1] >= cfg.red_min_saturation) & (hsv[..., 2] >= cfg.red_min_value)


@dataclass
class BoomView:
    """Красное в кадре: сколько его внизу и вверху, где и какого размера опущенная стрела."""

    down: int = 0
    up: int = 0
    bottom: int = None
    width: float = 0.0
    height: float = 0.0
    # Столбцы кадра с красным стрелы и столбцы, которые внизу закрыл высокий красный предмет.
    cols: tuple = None
    hidden: object = None


FANS = {}


def fan_maps(shape, cfg):
    """Карты из кадра в «веер» и обратно: в веере вертикали мира идут по столбцам."""
    height, width = shape[:2]
    key = (height, width, cfg.camera_pitch, cfg.camera_hfov)
    if key not in FANS:
        f = focal(width, cfg)
        v, u = np.mgrid[0:height, 0:width].astype(np.float32)
        # Камера наклонена вниз, и вертикали сходятся в точке под кадром. На горизонте масштаб 1.
        vanish = height / 2 + f / math.tan(max(cfg.camera_pitch, 1e-3))
        horizon = height / 2 - f * math.tan(cfg.camera_pitch)
        scale = (vanish - v) / (vanish - horizon)
        FANS[key] = ((width / 2 + (u - width / 2) * scale, v),
                     (width / 2 + (u - width / 2) / scale, v))
    return FANS[key]


def tall_mask(red, top, cfg):
    """Найти высокие предметы: красное, которое без разрыва идёт вниз от строки top."""
    to_fan, to_image = fan_maps(red.shape, cfg)
    fan = cv2.remap(red.astype(np.uint8), *to_fan, cv2.INTER_NEAREST)
    tall = np.zeros_like(fan)
    tall[top:] = np.cumprod(fan[top:], axis=0)
    if cfg.tall_spread:
        tall = cv2.dilate(tall, np.ones((1, 2 * cfg.tall_spread + 1), np.uint8))
    return cv2.remap(tall, *to_image, cv2.INTER_NEAREST).astype(bool)


def sector(width, f, bearing):
    half = f * math.tan(bearing)
    return max(0, int(width / 2 - half)), min(width, int(width / 2 + half) + 1)


def boom_pixels(image, cfg, hsv=None):
    """Посчитать красное опущенной стрелы (внизу перед роботом) и поднятой (высоко)."""
    height, width = image.shape[:2]
    f = focal(width, cfg)
    row = int(math.ceil(height / 2 + f * math.tan(cfg.boom_min_depression - cfg.camera_pitch)))
    row = min(max(row, 0), height)
    left, right = sector(width, f, cfg.boom_max_bearing)
    red = red_mask(image, cfg, hsv)
    # Высокие предметы ищем со строки чуть выше горизонта.
    top = max(0, int(round(height / 2 - f * math.tan(cfg.camera_pitch))) - cfg.tall_rows)
    tall = tall_mask(red, top, cfg)[row:]
    low = red[row:] & ~tall
    low[:, :left] = False
    low[:, right:] = False
    if cfg.boom_min_blob > 1 and low.any():
        count, labels, stats, _ = cv2.connectedComponentsWithStats(low.astype(np.uint8))
        small = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] < cfg.boom_min_blob)
        low &= ~np.isin(labels, small[small > 0])
    view = BoomView(down=int(np.count_nonzero(low)), hidden=tall.any(axis=0))
    high = int(height / 2 - f * math.tan(cfg.raised_min_elevation + cfg.camera_pitch))
    up_left, up_right = sector(width, f, cfg.raised_max_bearing)
    view.up = int(np.count_nonzero(red[:max(high, 0), up_left:up_right]))
    if view.down:
        lines = np.flatnonzero(low.any(axis=1))
        view.bottom = row + int(lines[-1])
        ahead = boom_distance(view.bottom, height, width, cfg)
        if ahead is not None:
            cols = np.flatnonzero(low.any(axis=0))
            view.cols = (int(cols[0]), int(cols[-1]) + 1)
            c, s = math.cos(cfg.camera_pitch), math.sin(cfg.camera_pitch)
            depth = c * ahead + s * (cfg.camera_height - cfg.boom_bottom)
            view.width = (cols[-1] - cols[0] + 1) * depth / f
            top_angle = cfg.camera_pitch + math.atan((row + int(lines[0]) + 0.5 - height / 2) / f)
            view.height = cfg.camera_height - ahead * math.tan(top_angle) - cfg.boom_bottom
    return view


def boom_state(view, cfg, cols=None):
    """Положение стрелы: 'closed', 'open' или None, если по кадру не понять."""
    # cols — столбцы, где стрелу последний раз видели опущенной. Если их закрыл высокий красный
    # предмет, например человек, то стрела пропала из виду, но её могли и не поднять.
    if view.down >= cfg.closed_pixels and view.width >= cfg.boom_min_width \
            and view.height <= cfg.boom_max_height:
        return CLOSED
    if view.down <= cfg.open_pixels and view.up >= cfg.raised_pixels:
        return None if boom_hidden(view, cfg, cols) else OPEN
    return None


def boom_hidden(view, cfg, cols):
    return cols is not None and view.hidden is not None \
        and bool(view.hidden[cols[0]:cols[1]].mean() > cfg.hidden_share)


def boom_distance(bottom, height, width, cfg):
    """Расстояние от камеры до стрелы по нижней строке её красного, м, или None."""
    f = focal(width, cfg)
    depression = cfg.camera_pitch + math.atan((bottom + 0.5 - height / 2) / f)
    if depression <= 0:
        return None
    return (cfg.camera_height - cfg.boom_bottom) / math.tan(depression)


def boom_line_distance(bottom, height, width, cfg):
    """Расстояние до стоп-линии по нижней строке красного стрелы, м, или None."""
    ahead = boom_distance(bottom, height, width, cfg)
    return None if ahead is None else ahead - cfg.line_to_boom


class LineTracker:
    """Проверка стоп-линии по нескольким кадрам: робот едет, а линия стоит на месте."""

    def measure(self, image):
        """Разобрать кадр: дальности до линий, положение стрелы, дальность до линии по стреле."""
        if self.grid_shape != image.shape[:2]:
            self.grid = ground_grid(image.shape, self.cfg)
            self.grid_shape = image.shape[:2]
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        lines = [d for d, _ in stop_lines(image, self.cfg, self.grid, hsv)]
        view = boom_pixels(image, self.cfg, hsv)
        state = boom_state(view, self.cfg, self.boom_cols)
        by_boom = None
        gone = view.down <= self.cfg.clear_share * self.closed_down \
            and (view.width or 0.0) < self.cfg.boom_min_width
        self.clear = state != CLOSED and gone and not boom_hidden(view, self.cfg, self.boom_cols)
        if state == CLOSED:
            self.closed_down = max(self.closed_down, view.down)
            self.boom_cols = view.cols
            by_boom = boom_line_distance(view.bottom, image.shape[0], image.shape[1], self.cfg)
        return lines, state, by_boom

    def confirm(self, here, lines, yaw=0.0):
        """Запомнить линии кадра и вернуть место подтверждённой линии на пути или None."""
        cfg = self.cfg
        tol = cfg.confirm_tolerance
        spots = [here + d for d in lines
                 if self.ignored is None or abs(here + d - self.ignored) > 2 * tol]
        keep = 4 * max(cfg.confirm_travel, 0.05)
        self.marks = [m for m in self.marks if here - m[0] <= keep][-59:] + [(here, spots, yaw)]
        # Ближе не проверить пол перед кромкой, а дальше line_max_distance линию не ищем.
        nearest = 0.05 + cfg.line_margin[1]
        expected = self.boom_line()
        for p in spots:
            if expected is not None and abs(p - expected) > cfg.line_boom_tolerance:
                continue
            view = [m for m in self.marks if nearest <= p - m[0] <= cfg.line_max_distance]
            hits = [(m[0], min(m[1], key=lambda q: abs(q - p)), m[2]) for m in view if m[1]]
            hits = [hit for hit in hits if abs(hit[1] - p) <= tol]
            if len(hits) < max(cfg.confirm_frames, cfg.confirm_share * len(view)):
                continue
            turn = [math.atan2(math.sin(hit[2] - yaw), math.cos(hit[2] - yaw)) for hit in hits]
            if max(turn) - min(turn) > cfg.confirm_max_turn:
                continue
            if hits[-1][0] - hits[0][0] >= cfg.confirm_travel - 1e-9:
                # Чем ближе линия, тем точнее она видна, поэтому берём последние находки.
                return float(np.median([hit[1] for hit in hits[-9:]]))
        return None

    def boom_line(self):
        """Место линии на пути по последним кадрам с опущенной стрелой или None."""
        if len(self.boom_marks) < 2:
            return None
        return float(np.median([p for _, p in self.boom_marks]))
