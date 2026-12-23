"""Стройка по лидару: где три блока и где среди них робот."""

from dataclasses import dataclass
import math

import numpy as np
from robocar_lidar.geometry import wrap
from robocar_lidar.scan import smooth_scan, split_clusters

# Быстрее робот не ездит и не поворачивает (м/с и рад/с). Если по одометрии вышло больше,
# она прыгнула.
MAX_SPEED = 0.8
MAX_TURN = 2.5

# Координаты стройки: ноль на оси полосы напротив первого блока, x вперёд, y влево.
# Блоки стоят по очереди слева и справа от оси. side = +1, если первый блок слева.


@dataclass(frozen=True)
class BlocksConfig:
    """Размеры и расстановка блоков, настройки их поиска в скане."""

    # По регламенту: шаг блоков вдоль полосы, смещение центра от оси, длина и ширина блока, м.
    block_spacing: float = 0.49
    block_offset: float = 0.188
    block_length: float = 0.085
    block_width: float = 0.18
    # На трассе блоки стоят не точно по разметке. Если layout_sigma больше 0, шаги и смещения
    # уточняются по скану. Это обычное отклонение от разметки, м. Если оно втрое больше,
    # расстановка не принимается. 0 — верить разметке.
    layout_sigma: float = 0.0
    # Блоки ставят руками, и расстояние между ними гуляет сильнее, чем смещение вбок,
    # поэтому допуск для шага свой. 0 — взять layout_sigma.
    step_sigma: float = 0.0
    # Лидар относительно оси колёс, м.
    lidar_x: float = -0.130
    # По скольким соседним лучам сглаживать скан медианой. Шум падает примерно вдвое,
    # а края блоков остаются на месте.
    median_window: int = 7
    # Дальше от робота блоки не ищем, м.
    max_range: float = 1.8
    # Если между соседними точками больше cluster_gap м, это разные предметы.
    cluster_gap: float = 0.06
    # Блок не крупнее max_cluster_size м, и точек на нём хотя бы min_cluster_points.
    max_cluster_size: float = 0.26
    min_cluster_points: int = 3
    # Насколько расстояние между двумя блоками может отличаться от разметки, м.
    # Нужно только при step_sigma = 0.
    pair_tolerance: float = 0.12
    # При подгонке точки дальше fit_gate м от блока не учитываем.
    fit_gate: float = 0.05
    # Точка лежит на блоке, если она не дальше inlier_distance м от его грани.
    inlier_distance: float = 0.03
    # Сколько таких точек нужно всего и отдельно на первом и втором блоках.
    min_points: int = 12
    min_block_points: int = 4
    # Наибольший разброс точек вокруг граней, м.
    max_rms: float = 0.02
    # Если в полосе (lane_half_width м в обе стороны) много точек мимо блоков, это не стройка.
    # max_stray_fraction — сколько их допускаем относительно точек на блоках.
    lane_half_width: float = 0.36
    max_stray_fraction: float = 0.15
    # Из вариантов расстановки сравниваем те, у которых точек на блоках не меньше count_share
    # от лучшего. Вариант с другой стороной должен быть хуже хотя бы в rival_ratio раз.
    count_share: float = 0.85
    rival_ratio: float = 1.5
    # Наибольший угол между роботом и осью полосы перед блоками, рад.
    max_start_heading: float = 1.0
    # При объезде важнее ближний блок. Вес точек наибольший в focus_ahead м впереди оси колёс
    # и спадает на расстоянии около focus_length м, но не ниже far_weight.
    focus_ahead: float = 0.15
    focus_length: float = 0.35
    far_weight: float = 0.05
    # Если при объезде разброс точек больше, скан пропускаем, м.
    track_rms: float = 0.02
    # Какую долю поправки по лидару принимаем за один скан.
    fit_gain: float = 0.5
    # Коридор, в который смотрит защитный останов: полуширина и передний край робота, м.
    corridor_half_width: float = 0.14
    corridor_front: float = 0.066


def nominal_layout(cfg):
    """Расстановка по разметке: два шага и смещения трёх блоков от оси."""
    return (cfg.block_spacing, cfg.block_spacing) + (cfg.block_offset,) * 3


def layout_spread(cfg):
    """Насколько шаги и смещения обычно отличаются от разметки."""
    return np.array([cfg.step_sigma or cfg.layout_sigma] * 2 + [cfg.layout_sigma] * 3)


def block_centers(side, cfg, layout=None):
    """Центры трёх блоков в координатах стройки, массив (3, 2)."""
    s1, s2, o1, o2, o3 = nominal_layout(cfg) if layout is None else layout
    return np.array([(0.0, side * o1), (s1, -side * o2), (s1 + s2, side * o3)])


def to_frame(points, pose):
    """Перевести точки из осей робота в координаты стройки; pose — где он стоит."""
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return np.column_stack((pose[0] + c * points[:, 0] - s * points[:, 1],
                            pose[1] + s * points[:, 0] + c * points[:, 1]))


def block_distance(points, side, cfg):
    """Расстояние от точек до ближайшего блока (внутри — с минусом) и его номер."""
    half = np.array((cfg.block_length / 2, cfg.block_width / 2))
    d = np.abs(points[:, None, :] - block_centers(side, cfg)[None, :, :]) - half
    outside = np.hypot(np.maximum(d[..., 0], 0.0), np.maximum(d[..., 1], 0.0))
    signed = outside + np.minimum(np.maximum(d[..., 0], d[..., 1]), 0.0)
    index = np.argmin(np.abs(signed), axis=1)
    return signed[np.arange(len(points)), index], index


def face_offset(points, sensor, side, cfg, layout):
    """Вектор от ближайшей видимой грани блока до каждой точки и номер блока."""
    # Грани, которые лидару не видны, пропускаем. Иначе передняя грань дальнего блока ляжет
    # на заднюю грань модели, и шаг выйдет короче на длину блока.
    half = np.array((cfg.block_length / 2, cfg.block_width / 2))
    centers = block_centers(side, cfg, layout)
    toward = np.asarray(sensor) - centers
    d = points[:, None, :] - centers[None, :, :]
    beyond = d - np.clip(d, -half, half)
    to_face = np.where(np.abs(toward) > half, d - np.sign(toward) * half, np.inf)
    # У каждого из трёх блоков по две грани: поперёк полосы и вдоль неё.
    offset = np.concatenate((np.stack((to_face[..., 0], beyond[..., 1]), axis=-1),
                             np.stack((beyond[..., 0], to_face[..., 1]), axis=-1)), axis=1)
    nearest = np.argmin(np.hypot(offset[..., 0], offset[..., 1]), axis=1)
    return offset[np.arange(len(points)), nearest], nearest % 3


def fit_pose(points, pose, side, cfg, gate=None, iterations=6, local=False):
    """Уточнить, где робот среди блоков, по точкам лидара на их гранях."""
    # Метод Гаусса — Ньютона: двигаем позу (x, y, th), пока точки не лягут на блоки. Точки
    # дальше gate от блоков не берём. С local ближний блок важнее остальных: если блоки стоят
    # неровно, поза нужна относительно того, который робот сейчас объезжает.
    # Возвращает позу, число точек и разброс.
    gate = cfg.fit_gate if gate is None else gate
    pose = np.array(pose, dtype=float)
    count, rms = 0, math.inf
    for _ in range(iterations):
        r, index = block_distance(to_frame(points, pose), side, cfg)
        use = np.abs(r) < gate
        count = int(use.sum())
        if count < 3:
            return tuple(pose), count, math.inf
        weight = np.ones(count)
        if local:
            ahead = cfg.block_spacing * index[use] - (pose[0] + cfg.focus_ahead)
            weight = cfg.far_weight + np.exp(-(ahead / cfg.focus_length) ** 2)
        rms = float(np.sqrt(np.sum(weight * r[use] ** 2) / weight.sum()))
        jac = np.empty((count, 3))
        for k in range(3):
            shifted = pose.copy()
            shifted[k] += 1e-4
            rk, _ = block_distance(to_frame(points[use], shifted), side, cfg)
            jac[:, k] = (rk - r[use]) / 1e-4
        # Маленькая добавка на диагонали: если видна одна грань, сдвиг вдоль неё не определить.
        normal = jac.T @ (weight[:, None] * jac) + 1e-3 * weight.sum() * np.eye(3)
        pose = pose - np.linalg.solve(normal, jac.T @ (weight * r[use]))
    pose[2] = wrap(pose[2])
    return tuple(pose), count, rms


def fit_layout(points, pose, side, cfg, start, sigma, gate=None, iterations=5, local=False):
    """Уточнить по точкам лидара сразу и позу робота, и расстановку блоков."""
    # Подбираем позу (x, y, th), два шага и три смещения. Расстановку тянет обратно к start,
    # и чем меньше sigma, тем сильнее. Поэтому блок, которого почти не видно, остаётся
    # на своём месте. Возвращает позу, расстановку, число точек и разброс.
    gate = cfg.fit_gate if gate is None else gate
    start = np.asarray(start, dtype=float)
    state = np.concatenate((np.asarray(pose, dtype=float), start))
    pull = np.diag(np.concatenate((np.zeros(3), (cfg.inlier_distance / 3 / sigma) ** 2)))
    lidar = np.array([(cfg.lidar_x, 0.0)])
    # Как сдвигается центр каждого блока (x, y), если изменить шаги и смещения.
    move_x = np.array([(0, 0, 0, 0, 0), (1, 0, 0, 0, 0), (1, 1, 0, 0, 0)], dtype=float)
    move_y = side * np.array([(0, 0, 1, 0, 0), (0, 0, 0, -1, 0), (0, 0, 0, 0, 1)], dtype=float)
    count, rms = 0, math.inf
    for _ in range(iterations):
        local_xy = to_frame(points, state[:3])
        offset, index = face_offset(local_xy, to_frame(lidar, state[:3])[0], side, cfg,
                                    state[3:])
        r = np.hypot(offset[:, 0], offset[:, 1])
        use = r < gate
        count = int(use.sum())
        if count < 3:
            return tuple(state[:3]), tuple(state[3:]), count, math.inf
        r, index = r[use], index[use]
        weight = np.ones(count)
        if local:
            ahead = block_centers(side, cfg, state[3:])[index, 0] - (state[0] + cfg.focus_ahead)
            weight = cfg.far_weight + np.exp(-(ahead / cfg.focus_length) ** 2)
        rms = float(np.sqrt(np.sum(weight * r ** 2) / weight.sum()))
        # Производные расстояния до грани. По самой точке это единичный вектор от грани,
        # по остальным величинам — через правило сложной функции.
        nx, ny = (offset[use] / np.maximum(r, 1e-9)[:, None]).T
        dx, dy = (local_xy[use] - state[:2]).T
        jac = np.column_stack((nx, ny, ny * dx - nx * dy,
                               -nx[:, None] * move_x[index] - ny[:, None] * move_y[index]))
        normal = jac.T @ (weight[:, None] * jac) + pull
        normal[:3, :3] += 1e-3 * weight.sum() * np.eye(3)
        gradient = jac.T @ (weight * r)
        gradient[3:] += pull[3:, 3:] @ (state[3:] - start)
        state = state - np.linalg.solve(normal, gradient)
    state[2] = wrap(state[2])
    return tuple(state[:3]), tuple(state[3:]), count, rms


def third_step(centers, pose, step, side, cfg):
    """Второй шаг, если третий блок уже виден, иначе None."""
    local = to_frame(np.array(centers), pose)
    ahead = local[:, 0] + cfg.block_length / 2 - step
    ok = (np.abs(ahead - cfg.block_spacing) <= 3 * cfg.step_sigma) \
        & (np.abs(local[:, 1] - side * cfg.block_offset) < 0.12)
    return float(ahead[ok].min()) if ok.any() else None


def pose_before_second(pose, layout):
    """Робот ещё не доехал до середины между первым и вторым блоками."""
    return pose[0] < layout[0] / 2


def find_blocks(scan_xy, cfg):
    """Найти блоки в скане: поза робота, side и расстановка, или None."""
    # Перебираем пары групп точек: вдруг это первый и второй блоки, слева или справа.
    # Каждый вариант уточняем подгонкой. Он годится, если робот стоит перед первым блоком
    # и смотрит вдоль полосы, на обоих блоках хватает точек, а лишнего в полосе мало.
    clusters = split_clusters(scan_xy, cfg)
    if len(clusters) < 2:
        return None
    points = np.vstack(clusters)
    centers = [c.mean(axis=0) for c in clusters]
    pair = math.hypot(cfg.block_spacing, 2 * cfg.block_offset)
    slant = math.atan2(2 * cfg.block_offset, cfg.block_spacing)
    nominal = nominal_layout(cfg)
    spread = layout_spread(cfg)
    found = []
    for i, first in enumerate(centers):
        for j, second in enumerate(centers):
            delta = second - first
            if i == j:
                continue
            if cfg.step_sigma > 0:
                # Шаг находим по расстоянию между блоками, смещения берём по разметке.
                step = math.sqrt(max(delta @ delta - (2 * cfg.block_offset) ** 2, 0.0))
                if abs(step - cfg.block_spacing) > 3 * cfg.step_sigma + 0.05:
                    continue
                slant = math.atan2(2 * cfg.block_offset, step)
            elif abs(math.hypot(*delta) - pair) > cfg.pair_tolerance:
                continue
            for side in (1, -1):
                # Линия от первого блока ко второму идёт под углом -side * slant к оси полосы.
                th = -(math.atan2(delta[1], delta[0]) + side * slant)
                if abs(wrap(th)) > cfg.max_start_heading + 0.3:
                    continue
                c, s = math.cos(th), math.sin(th)
                guess = (-(c * first[0] - s * first[1]) - cfg.block_length / 2,
                         side * cfg.block_offset - (s * first[0] + c * first[1]), th)
                layout = nominal
                if cfg.layout_sigma > 0:
                    if cfg.step_sigma > 0:
                        # Третий блок может быть ещё закрыт ближними, тогда считаем шаги равными.
                        last = third_step(centers, guess, step, side, cfg)
                        layout = (step, step if last is None else last) + nominal[2:]
                    pose, layout, count, _ = fit_layout(
                        points, guess, side, cfg, layout, spread,
                        gate=2 * cfg.fit_gate, iterations=6)
                    if count < cfg.min_points:
                        continue
                    pose, layout, _, _ = fit_layout(points, pose, side, cfg, layout, spread,
                                                    iterations=3)
                    if (np.abs(np.subtract(layout, nominal)) > 3 * spread).any():
                        continue
                else:
                    pose, _, _ = fit_pose(points, guess, side, cfg, gate=2 * cfg.fit_gate)
                    pose, _, _ = fit_pose(points, pose, side, cfg, iterations=3)
                if pose[0] > 0 or abs(pose[2]) > cfg.max_start_heading:
                    continue
                local = to_frame(points, pose)
                if cfg.layout_sigma > 0:
                    lidar = to_frame(np.array([(cfg.lidar_x, 0.0)]), pose)[0]
                    offset, index = face_offset(local, lidar, side, cfg, layout)
                    r = np.hypot(offset[:, 0], offset[:, 1])
                else:
                    r, index = block_distance(local, side, cfg)
                good = np.abs(r) < cfg.inlier_distance
                per_block = np.bincount(index[good], minlength=3)
                if good.sum() < cfg.min_points or per_block[:2].min() < cfg.min_block_points:
                    continue
                rms = float(np.sqrt(np.mean(r[good] ** 2)))
                # Точки в полосе от робота до конца стройки.
                in_lane = (np.abs(local[:, 1]) < cfg.lane_half_width) \
                    & (local[:, 0] > pose[0]) & (local[:, 0] < layout[0] + layout[1] + 0.15)
                stray = int((in_lane & ~good).sum())
                if rms > cfg.max_rms or stray > cfg.max_stray_fraction * good.sum():
                    continue
                found.append((rms, int(good.sum()), pose, side, layout))
    if not found:
        return None
    # Из вариантов, где на блоки легло почти столько же точек, что у лучшего, берём самый
    # точный. Если вариант с другой стороной почти не хуже, ждём следующего скана.
    most = max(item[1] for item in found)
    found = sorted(item for item in found if item[1] >= cfg.count_share * most)
    rms, _, pose, side, layout = found[0]
    if any(item[3] != side and item[0] < cfg.rival_ratio * rms for item in found[1:]):
        return None
    return pose, side, layout


class BlockTracker:
    """Знает, где робот среди блоков: едет по одометрии и поправляется по скану."""

    def odom_at(self, stamp):
        """Где робот был по одометрии в момент stamp: (x, y, yaw)."""
        items = list(self.history)
        for older, newer in zip(items, items[1:]):
            if older[0] <= stamp <= newer[0] and newer[0] > older[0]:
                k = (stamp - older[0]) / (newer[0] - older[0])
                return (older[1] + k * (newer[1] - older[1]),
                        older[2] + k * (newer[2] - older[2]),
                        older[3] + k * wrap(newer[3] - older[3]))
        nearest = min(items, key=lambda item: abs(item[0] - stamp))
        return nearest[1:]

    def from_odom(self, x, y, yaw):
        c, s = math.cos(self.turn), math.sin(self.turn)
        return (self.shift[0] + c * x - s * y, self.shift[1] + s * x + c * y,
                wrap(yaw + self.turn))

    def anchor(self, odom, pose):
        """Запомнить, что место odom по одометрии — это pose в координатах стройки."""
        self.turn = wrap(pose[2] - odom[2])
        c, s = math.cos(self.turn), math.sin(self.turn)
        self.shift = (pose[0] - (c * odom[0] - s * odom[1]),
                      pose[1] - (s * odom[0] + c * odom[1]))

    def new_scan(self, obs):
        """Запомнить одометрию и сказать, пришёл ли новый скан."""
        if self.history:
            last = self.history[-1]
            dt = max(obs.now - last[0], 0.0)
            moved = math.hypot(obs.x - last[1], obs.y - last[2])
            turned = abs(wrap(obs.yaw - last[3]))
            if moved > 0.05 + MAX_SPEED * dt or turned > 0.2 + MAX_TURN * dt:
                # Одометрия прыгнула: её сбросили или пришло первое сообщение. Сам робот никуда
                # не делся, поэтому привязываем новые координаты к той же позе среди блоков.
                pose = self.from_odom(*last[1:])
                self.history.clear()
                self.anchor((obs.x, obs.y, obs.yaw), pose)
            else:
                self.blind += moved
        self.history.append((obs.now, obs.x, obs.y, obs.yaw))
        if obs.scan_xy is None or obs.scan_stamp is None or obs.scan_stamp == self.last_scan:
            return False
        self.last_scan = obs.scan_stamp
        return True

    def correct(self, obs):
        """Поправить позу и расстановку по новому скану."""
        cfg = self.cfg
        scan = smooth_scan(obs.scan_xy, cfg)
        near = scan[np.hypot(scan[:, 0], scan[:, 1]) <= cfg.max_range]
        if len(near) < cfg.min_block_points:
            return
        odom = self.odom_at(obs.scan_stamp)
        guess = self.from_odom(*odom)
        layout = self.layout
        if layout is None:
            pose, count, rms = fit_pose(near, guess, self.side, cfg, local=True)
        else:
            if cfg.step_sigma > 0 and pose_before_second(guess, layout):
                # Третий блок показался далеко от того места, где его ждали. Подгонка сама
                # до него не дотянется.
                centers = [c.mean(axis=0) for c in split_clusters(near, cfg)]
                last = third_step(centers, guess, layout[0], self.side, cfg) if centers else None
                if last is not None and abs(last - layout[1]) > 0.5 * cfg.fit_gate:
                    layout = (layout[0], last) + tuple(layout[2:])
            # Вблизи блоки видно лучше, чем в начале, поэтому расстановку уточняем и дальше.
            pose, layout, count, rms = fit_layout(near, guess, self.side, cfg, layout,
                                                  layout_spread(cfg) / 3, local=True)
        if count < cfg.min_block_points or rms > cfg.track_rms:
            return
        self.blind = 0.0
        g = cfg.fit_gain
        if layout is not None:
            self.layout = tuple(a + g * (b - a) for a, b in zip(self.layout, layout))
        self.anchor(odom, (guess[0] + g * (pose[0] - guess[0]),
                           guess[1] + g * (pose[1] - guess[1]),
                           guess[2] + g * wrap(pose[2] - guess[2])))
