"""Поиск ряда синих парковочных клеток на кадре: ближний край, конец и направление."""

from dataclasses import dataclass
import math

import cv2
import numpy as np


@dataclass(frozen=True)
class ParkingRowConfig:
    """Параметры поиска клеток."""

    # Где стоит камера: вынос вперёд от оси колёс и высота над полом (м), наклон вниз и
    # угол обзора (рад, это 115 градусов).
    camera_x: float = 0.06
    camera_height: float = 0.103
    camera_pitch: float = 0.20
    camera_hfov: float = 2.0071286
    # Синие клетки ищутся в HSV между blue_lower и blue_upper. Асфальт на трассе того же тона,
    # только бледнее, поэтому клетку сравниваем с асфальтом перед роботом: её насыщенность
    # выше на blue_s_margin, а цветность (max - min по BGR) — в blue_chroma_ratio раз.
    # Свет в комнате меняет и клетку, и асфальт, а разница между ними остаётся. Ниже
    # blue_lower[1] и blue_min_chroma пороги не опускаются. blue_blur — окно сглаживания от
    # шума камеры в темноте.
    blue_lower: tuple = (95, 50, 50)
    blue_upper: tuple = (118, 255, 255)
    blue_min_chroma: int = 15
    blue_s_margin: int = 35
    blue_chroma_ratio: float = 1.8
    blue_blur: int = 5
    # Во сколько раз клетка ярче асфальта. 0 — не проверять.
    blue_value_ratio: float = 0.0
    # Ближний край ищем на линиях пола от edge_near до edge_far м вперёд с шагом edge_step,
    # на каждой — слева от робота в пределах edge_left м. edge_rows — на скольких линиях он
    # должен найтись.
    edge_near: float = 0.45
    edge_far: float = 1.2
    edge_step: float = 0.05
    edge_left: tuple = (0.2, 1.3)
    edge_rows: int = 8
    # Станция начинается, когда край клеток слева на таком расстоянии (м) и почти параллелен
    # курсу (угол до edge_angle рад).
    edge_distance: tuple = (0.25, 0.6)
    edge_angle: float = 0.26
    # Клетки видны и с других прямых трассы. На прямой парковки перед ними сразу асфальт, а на
    # остальных — светлый пол острова и сплошная жёлтая лента. Остров засчитан, если светлого
    # пола в полосе gap_depth (м от края к роботу) не меньше gap_light или лента занимает не
    # меньше gap_tape длины в полосе tape_depth.
    gap_depth: tuple = (0.03, 0.13)
    # Светлый пол: насыщенность до floor_light[0], яркость от floor_light[1]. Он ярче асфальта
    # в floor_value_ratio раз, а его цветность не больше floor_chroma_ratio от цветности
    # асфальта. Блик на асфальте остаётся синеватым и сюда не попадает.
    floor_light: tuple = (60, 60)
    floor_value_ratio: float = 1.2
    floor_chroma_ratio: float = 0.7
    gap_light: float = 0.3
    tape_depth: tuple = (0.15, 0.40)
    tape_hue: tuple = (16, 35)
    tape_min_saturation: int = 80
    gap_tape: float = 0.5
    # Перед настоящим краем синего не больше этой доли. Если больше, прямая прошла через сами
    # клетки: так бывает, когда робот смотрит на ряд наискось.
    gap_blue: float = 0.3
    # Шаг клеток вдоль ряда, м.
    cell_pitch: float = 0.54
    # Где смотрим цвет соседней с коробом клетки: полуширина вдоль ряда и глубина от края, м.
    probe_half: float = 0.12
    probe_depth: tuple = (0.06, 0.30)
    probe_min_samples: int = 20
    # Доля синего: от blue_yes — клетка есть, до blue_no — её нет, между ними непонятно.
    blue_yes: float = 0.6
    blue_no: float = 0.25
    # Конец ряда ищем вдоль края в пределах empty_range м. За ним end_gap м почти без синего:
    # разделительная линия и блик на клетке короче. Перед ним на такой же длине набирается
    # хотя бы end_run м уверенно синего. У самого конца клетка в кадре тонкая и бледная,
    # поэтому вплотную к нему хватает следов синего.
    empty_range: tuple = (0.2, 1.5)
    end_gap: float = 0.30
    end_run: float = 0.12
    # На какой глубине от края смотрим цвет, м. Предмет в глубине клетки эту полосу не закрывает.
    end_depth: tuple = (0.04, 0.22)
    # Другой способ найти конец ряда — по резкой границе синей клетки и белого поля за ней.
    # Он нужен на глянцевом полу: синяя стена отражается тем же цветом, что и клетки, и
    # ближний край по цвету не найти. step_white — во сколько раз белое ярче асфальта,
    # 0 — искать по ближнему краю.
    step_white: float = 0.0
    # Наибольшая насыщенность белого.
    step_white_s: int = 70
    # Наименьшая цветность синего и во сколько раз оно ярче асфальта.
    step_chroma: int = 55
    step_value: float = 1.05
    # Границу ищем на лучах вдоль полосы, сдвинутых влево на столько метров (от и до).
    step_left: tuple = (0.50, 0.80)
    # Жёлтая лента вдоль ряда: тон от и до, минимальная насыщенность.
    step_yellow: tuple = (8, 35, 28)
    # От видимого края этой ленты до клеток, м.
    tape_gap: float = 0.11
    # Станция включается, когда до конца ряда осталось не больше стольких метров.
    step_start: float = 1.25


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def project(fwd, left, cfg, width=640, height=480):
    """Перевести точки пола (вперёд и влево от base_link) в пиксели; за камерой — NaN."""
    f = width / (2.0 * math.tan(cfg.camera_hfov / 2.0))
    c, s = math.cos(cfg.camera_pitch), math.sin(cfg.camera_pitch)
    ahead = np.asarray(fwd, dtype=float) - cfg.camera_x
    depth = c * ahead + s * cfg.camera_height
    vertical = c * cfg.camera_height - s * ahead
    ok = depth > 1e-3
    depth = np.where(ok, depth, np.nan)
    u = (width - 1) / 2 - f * np.asarray(left, dtype=float) / depth
    v = (height - 1) / 2 + f * vertical / depth
    return u, v


def sample(mask, fwd, left, cfg):
    """Взять значения маски в точках пола и отметить, какие точки попали в кадр."""
    height, width = mask.shape
    u, v = project(fwd, left, cfg, width, height)
    inside = np.isfinite(u) & np.isfinite(v)
    ui = np.where(inside, np.round(np.nan_to_num(u)), -1).astype(int)
    vi = np.where(inside, np.round(np.nan_to_num(v)), -1).astype(int)
    inside &= (ui >= 0) & (ui < width) & (vi >= 0) & (vi < height)
    hit = np.zeros(inside.shape, dtype=bool)
    hit[inside] = mask[vi[inside], ui[inside]] > 0
    return hit, inside


def chroma(image):
    """Цветность: разница между самым ярким и самым тёмным каналом BGR."""
    return (image.max(axis=2) - image.min(axis=2)).astype(np.int16)


def blue_mask(image, cfg):
    if cfg.blue_blur > 1:
        image = cv2.medianBlur(image, cfg.blue_blur)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    colour = chroma(image)
    value, tint, sat = lane_floor(hsv, colour, cfg)
    lower = np.array(cfg.blue_lower, np.uint8)
    lower[1] = min(255, max(cfg.blue_lower[1], int(sat + cfg.blue_s_margin)))
    mask = cv2.inRange(hsv, lower, np.array(cfg.blue_upper, np.uint8))
    mask[colour < max(cfg.blue_min_chroma, cfg.blue_chroma_ratio * tint)] = 0
    if cfg.blue_value_ratio > 0:
        mask[hsv[..., 2] < cfg.blue_value_ratio * value] = 0
    return mask


def lane_floor(hsv, colour, cfg):
    """Яркость, цветность и насыщенность асфальта прямо перед роботом."""
    fwd, left = np.meshgrid(np.linspace(0.2, 0.6, 9), np.linspace(-0.15, 0.15, 7))
    height, width = hsv.shape[:2]
    u, v = project(fwd, left, cfg, width, height)
    ui, vi = np.round(u).astype(int), np.round(v).astype(int)
    ok = (ui >= 0) & (ui < width) & (vi >= 0) & (vi < height)
    if not ok.any():
        return 0.0, 0.0, 0.0
    ui, vi = ui[ok], vi[ok]
    # Перед роботом бывают стрелки и линии, но асфальт темнее их, поэтому нижний квартиль.
    return (float(np.percentile(hsv[vi, ui, 2], 25)), float(np.median(colour[vi, ui])),
            float(np.median(hsv[vi, ui, 1])))


def light_mask(image, cfg):
    """Маска светлого пола острова: он ярче и бледнее асфальта."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    colour = chroma(image)
    value, tint, _ = lane_floor(hsv, colour, cfg)
    mask = cv2.inRange(hsv, np.array((0, 0, cfg.floor_light[1]), np.uint8),
                       np.array((179, cfg.floor_light[0], 255), np.uint8))
    mask[(hsv[..., 2] < cfg.floor_value_ratio * value)
         | (colour > cfg.floor_chroma_ratio * tint)] = 0
    return mask


def tape_mask(image, cfg):
    """Маска жёлтой ленты."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, np.array((cfg.tape_hue[0], cfg.tape_min_saturation, 60), np.uint8),
                       np.array((cfg.tape_hue[1], 255, 255), np.uint8))


def before_edge(mask, edge, depth, cfg, rows=6):
    """Посмотреть маску в полосе depth перед краем клеток: строки вдоль ряда, столбцы вглубь."""
    u = np.array([math.cos(edge.angle), math.sin(edge.angle)])
    n = np.array([-math.sin(edge.angle), math.cos(edge.angle)])
    along = np.arange(cfg.edge_near, cfg.edge_far + 1e-9, cfg.edge_step)
    dd, aa = np.meshgrid(edge.distance - np.linspace(depth[0], depth[1], rows), along)
    pts = aa[..., None] * u + dd[..., None] * n
    return sample(mask, pts[..., 0], pts[..., 1], cfg)


def gap_light(mask, edge, cfg):
    """Доля маски (светлый пол или синее) в полосе gap_depth перед клетками или None."""
    hit, inside = before_edge(mask, edge, cfg.gap_depth, cfg)
    if inside.sum() < 20:
        return None
    return float(hit[inside].mean())


def gap_tape(mask, edge, cfg):
    """На какой доле длины перед клетками видна жёлтая лента, или None."""
    hit, inside = before_edge(mask, edge, cfg.tape_depth, cfg, rows=26)
    seen = inside.any(axis=1)
    if seen.sum() < 5:
        return None
    return float((hit & inside).any(axis=1)[seen].mean())


def island_before(image, edge, cfg):
    """Проверить, что перед клетками остров или его лента, то есть мы не на той прямой."""
    light = gap_light(light_mask(image, cfg), edge, cfg)
    tape = gap_tape(tape_mask(image, cfg), edge, cfg)
    if light is None and tape is None:
        return True  # пола перед краем не видно, лучше не начинать
    return (light is not None and light >= cfg.gap_light) \
        or (tape is not None and tape >= cfg.gap_tape)


@dataclass
class Edge:
    """Ближний край ряда в base_link: расстояние до прямой и её угол к курсу."""

    distance: float
    angle: float
    rows: int


def near_edge(mask, cfg):
    """Найти прямую вдоль ближнего края клеток слева или вернуть None."""
    fwd = np.arange(cfg.edge_near, cfg.edge_far + 1e-9, cfg.edge_step)
    left = np.arange(cfg.edge_left[0], cfg.edge_left[1], 0.01)
    grid_f, grid_l = np.meshgrid(fwd, left, indexing='ij')
    hit, _ = sample(mask, grid_f, grid_l, cfg)
    # Край — это первые три синие точки подряд. Если линия синяя с самого начала, её
    # пропускаем: у горизонта так отражаются синие стены.
    run = hit[:, :-2] & hit[:, 1:-1] & hit[:, 2:]
    found = run.any(axis=1) & (np.argmax(run, axis=1) >= 3)
    if found.sum() < cfg.edge_rows:
        return None
    f = fwd[found]
    lat = left[np.argmax(run[found], axis=1)]
    slope, offset = np.polyfit(f, lat, 1)
    keep = np.abs(lat - (offset + slope * f)) < 0.03
    if keep.sum() < cfg.edge_rows:
        return None
    slope, offset = np.polyfit(f[keep], lat[keep], 1)
    angle = math.atan(slope)
    return Edge(distance=offset * math.cos(angle), angle=angle, rows=int(keep.sum()))


def probe_blue(mask, marker, edge, step, cfg):
    """Доля синего в соседней с коробом клетке (step = +-1 вдоль ряда) или None."""
    # Ряд идёт под углом edge.angle к курсу, вглубь клетки — по нормали влево.
    u = np.array([math.cos(edge.angle), math.sin(edge.angle)])
    n = np.array([-math.sin(edge.angle), math.cos(edge.angle)])
    along = float(marker @ u) + step * cfg.cell_pitch
    t = np.linspace(-cfg.probe_half, cfg.probe_half, 7)
    d = np.linspace(cfg.probe_depth[0], cfg.probe_depth[1], 7) + edge.distance
    tt, dd = np.meshgrid(t + along, d)
    pts = tt[..., None] * u + dd[..., None] * n
    hit, inside = sample(mask, pts[..., 0], pts[..., 1], cfg)
    if inside.sum() < cfg.probe_min_samples:
        return None
    return float(hit[inside].mean())


def row_end(mask, edge, cfg, step=0.02):
    """Найти дальний конец ряда: сколько до него метров вдоль края от base_link, или None."""
    u = np.array([math.cos(edge.angle), math.sin(edge.angle)])
    n = np.array([-math.sin(edge.angle), math.cos(edge.angle)])
    along = np.arange(cfg.empty_range[0], cfg.empty_range[1] + 1e-9, step)
    depth = edge.distance + np.linspace(cfg.end_depth[0], cfg.end_depth[1], 7)
    aa, dd = np.meshgrid(along, depth, indexing='ij')
    pts = aa[..., None] * u + dd[..., None] * n
    hit, inside = sample(mask, pts[..., 0], pts[..., 1], cfg)
    seen = inside.sum(axis=1) >= 5
    share = hit.sum(axis=1) / np.maximum(inside.sum(axis=1), 1)
    blue = seen & (share >= cfg.blue_yes)
    clear = seen & (share <= cfg.blue_no)
    gap = max(1, int(round(cfg.end_gap / step)))
    run = max(1, int(round(cfg.end_run / step)))
    for i in range(gap, len(along) - gap + 1):
        if clear[i:i + gap].all() and seen[i - 2:i].all() and not clear[i - 2:i].all() \
                and blue[i - gap:i].sum() >= run:
            return float(along[i] - step / 2)
    return None


def runs(mask):
    """Сколько True подряд накопилось к каждой точке, если идти по первой оси."""
    count = np.zeros(mask.shape, int)
    count[0] = mask[0]
    for i in range(1, len(mask)):
        count[i] = (count[i - 1] + 1) * mask[i]
    return count


def row_step(image, cfg, step=0.02):
    """Найти конец ряда по границе синего и белого: (Edge, метров до конца) или None."""
    if cfg.blue_blur > 1:
        image = cv2.medianBlur(image, cfg.blue_blur)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    colour = chroma(image)
    floor = lane_floor(hsv, colour, cfg)[0]
    white = (hsv[..., 2] >= cfg.step_white * floor) & (hsv[..., 1] <= cfg.step_white_s)
    blue = (hsv[..., 0] >= cfg.blue_lower[0]) & (hsv[..., 0] <= cfg.blue_upper[0]) \
        & (colour >= cfg.step_chroma) & (hsv[..., 2] >= cfg.step_value * floor)
    along = np.arange(0.3, 1.6, step)
    left = np.arange(cfg.step_left[0], cfg.step_left[1] + 1e-9, 0.03)
    grid_a, grid_l = np.meshgrid(along, left, indexing='ij')
    is_white, inside = sample(white, grid_a, grid_l, cfg)
    is_blue, _ = sample(blue, grid_a, grid_l, cfg)
    # За границей нужно хотя бы 0.2 м белого, а на 0.24 м перед ней — хотя бы 0.12 м синего.
    ahead = runs((is_white & inside)[::-1])[::-1]
    before = np.cumsum(is_blue & inside, axis=0)
    points = []
    for j, y in enumerate(left):
        for i in range(6, len(along) - 10):
            if ahead[i, j] >= 10 and not is_white[i - 1, j] \
                    and before[i - 1, j] - before[max(0, i - 13), j] >= 6:
                points.append((y, along[i] - step / 2))
                break
    if len(points) < 5:
        return None
    y, x = np.array(points).T
    near = np.abs(x - np.median(x)) < 0.10
    if near.sum() < 5:
        return None
    slope, offset = np.polyfit(y[near], x[near], 1)
    if np.abs(x[near] - offset - slope * y[near]).max() > 0.05:
        return None
    # Направление ряда и расстояние до него берём по жёлтой ленте и пунктиру вдоль клеток.
    yellow = (hsv[..., 0] >= cfg.step_yellow[0]) & (hsv[..., 0] <= cfg.step_yellow[1]) \
        & (hsv[..., 1] >= cfg.step_yellow[2]) & (hsv[..., 2] >= cfg.step_value * floor)
    rows = np.arange(0.40, 1.3, 0.03)
    lat = np.arange(0.15, 0.75, 0.01)
    grid_a, grid_l = np.meshgrid(rows, lat, indexing='ij')
    tape = sample(yellow, grid_a, grid_l, cfg)[0]
    found = tape.any(axis=1)
    if found.sum() < 7:
        return None
    f, y = rows[found], lat[np.argmax(tape[found], axis=1)]
    pairs = [(i, j) for i in range(len(f)) for j in range(i + 4, len(f))]
    if not pairs:
        return None
    lines = [((y[j] - y[i]) / (f[j] - f[i]), i) for i, j in pairs]
    votes = [(np.abs(y - y[i] - k * (f - f[i])) < 0.02).sum() for k, i in lines]
    k, i = lines[int(np.argmax(votes))]
    good = np.abs(y - y[i] - k * (f - f[i])) < 0.02
    if good.sum() < 7:
        return None
    k, y0 = np.polyfit(f[good], y[good], 1)
    angle = math.atan(k)
    # Где граница пересекает край ряда.
    lateral = (y0 + k * offset + cfg.tape_gap) / (1 - k * slope)
    ahead_x = offset + slope * lateral
    c, s = math.cos(angle), math.sin(angle)
    return (Edge(distance=c * y0 + cfg.tape_gap, angle=angle, rows=int(good.sum())),
            c * ahead_x + s * lateral)


class RowTracker:
    """Копит находки конца ряда: робот едет, а конец остаётся на одном месте пути."""

    def look(self, obs):
        if obs.image is None:
            return None
        self.mask = blue_mask(obs.image, self.cfg)
        return near_edge(self.mask, self.cfg)

    def see_step(self, obs):
        """Поискать границу клетки на новом кадре; True, если находка попала в views."""
        if obs.image is None or (self.stamp is not None and obs.image_stamp == self.stamp):
            return False
        self.stamp = obs.image_stamp
        found = row_step(obs.image, self.cfg)
        if found is None:
            return False
        edge, end = found
        if abs(edge.angle) > self.cfg.edge_angle or not 0.3 <= edge.distance <= 0.8 \
                or not 0.4 <= end <= self.cfg.step_start:
            return False
        view = (obs.path + end, edge.distance, self.course(obs) + edge.angle)
        self.views = [v for v in self.views if abs(v[0] - view[0]) < 0.15][-9:] + [view]
        return True

    def row(self, obs):
        """Собрать находки: метров до конца ряда, расстояние до ряда и его угол к роботу."""
        end = float(np.median([v[0] for v in self.views[-5:]])) - obs.path
        yaw = math.atan2(np.mean([math.sin(v[2]) for v in self.views]),
                         np.mean([math.cos(v[2]) for v in self.views]))
        return end, float(np.median([v[1] for v in self.views])), wrap(yaw - self.course(obs))
