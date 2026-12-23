"""Парковка по лидару: какая клетка занята и где в ней стоит предмет."""

from dataclasses import dataclass

import numpy as np
from robocar_lidar.geometry import rotate


@dataclass(frozen=True)
class ParkingCellsConfig:
    """Размеры предмета и границы клетки."""

    # Лидар относительно оси колёс, м. От этого зависит, какие грани короба он видит.
    lidar_x: float = -0.130
    # Короб в занятой клетке: размеры вдоль ряда и вглубь, м.
    marker_size: tuple = (0.12, 0.18)
    # На какой глубине от края клеток ждать его центр и насколько можно ошибиться, м.
    marker_depth: float = 0.37
    marker_tolerance: float = 0.15
    # Если точек лидара меньше, предметом их не считаем.
    marker_points: int = 5
    # Где в клетке искать точки: отступ от боковых границ и глубина от края, м.
    cell_inset: float = 0.08
    cell_depth: tuple = (0.10, 0.62)


def clusters(points, gap=0.08):
    """Разбить точки на группы, где соседи ближе gap; самые большие первыми."""
    left = list(range(len(points)))
    groups = []
    while left:
        group = [left.pop()]
        i = 0
        while i < len(group):
            d = np.hypot(*(points[left] - points[group[i]]).T) if left else np.array([])
            near = [left[k] for k in np.flatnonzero(d < gap)]
            left = [j for j in left if j not in near]
            group += near
            i += 1
        groups.append(points[group])
    return sorted(groups, key=len, reverse=True)


def box_center(points, viewpoint, size):
    """Найти центр короба, стоящего вдоль осей, по граням, видным из viewpoint."""
    center = []
    for k in range(2):
        rel = points[:, k] - viewpoint[k]
        lo, hi = points[:, k].min(), points[:, k].max()
        if (rel > 0).all():
            center.append(lo + size[k] / 2)  # видна ближняя грань
        elif (rel < 0).all():
            center.append(hi - size[k] / 2)
        else:
            center.append((lo + hi) / 2)  # грань видна целиком
    return np.array(center)


def find_marker(points, viewpoint, cfg, depth_range, along_range=(-0.8, 1.8)):
    """Найти короб среди точек: его центр (x вдоль ряда, y вглубь) или None."""
    if points is None or len(points) == 0:
        return None
    pts = np.asarray(points, dtype=float)
    sel = pts[(pts[:, 1] >= depth_range[0]) & (pts[:, 1] <= depth_range[1])
              & (pts[:, 0] >= along_range[0]) & (pts[:, 0] <= along_range[1])]
    for group in clusters(sel):
        if len(group) < cfg.marker_points:
            break
        # Похоже на короб: группа не больше его сторон, и хотя бы одна сторона длиннее 6 см.
        span = group.max(axis=0) - group.min(axis=0)
        if span[0] <= cfg.marker_size[0] + 0.05 and span[1] <= cfg.marker_size[1] + 0.05 \
                and span.max() >= 0.06:
            return box_center(group, viewpoint, cfg.marker_size)
    return None


def cell_points(points, lo, hi, depth):
    """Посчитать точки лидара в клетке: lo..hi вдоль ряда, depth вглубь."""
    if points is None or len(points) == 0:
        return 0
    pts = np.asarray(points, dtype=float)
    return int(np.count_nonzero((pts[:, 0] >= lo) & (pts[:, 0] <= hi)
                                & (pts[:, 1] >= depth[0]) & (pts[:, 1] <= depth[1])))


class CellChecker:
    """Проверяет по лидару предмет в клетке, пока робот к ней подъезжает."""

    def refine(self, obs, x, y, yaw):
        """Уточнить центр короба по скану."""
        if self.virtual or obs.scan_xy is None or len(obs.scan_xy) == 0:
            return
        pts = rotate(obs.scan_xy, yaw) + (x, y)
        view = rotate([[self.cfg.lidar_x, 0.0]], yaw)[0] + (x, y)
        near = np.hypot(*(pts - self.marker).T) < 0.25
        if near.sum() < self.cfg.marker_points:
            return
        center = box_center(pts[near], view, self.cfg.marker_size)
        if np.hypot(*(center - self.marker)) > 0.1:
            return
        self.marker_count += 1
        self.marker = self.marker + (center - self.marker) / min(self.marker_count, 20)

    def taken(self, obs, x, y, yaw):
        """Занята ли клетка, перед которой стоит робот."""
        if obs.scan_xy is None or len(obs.scan_xy) == 0:
            return False
        cfg = self.cfg
        axis, _, _ = self.targets()
        pts = rotate(obs.scan_xy, yaw) + (x, y)
        front = self.marker[1] - cfg.marker_depth
        half = cfg.cell_pitch / 2 - 0.06
        return cell_points(pts, axis - half, axis + half,
                           (front + 0.05, front + cfg.cell_depth[1])) >= cfg.marker_points
