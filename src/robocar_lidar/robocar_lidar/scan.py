"""Обработка скана: точки вокруг робота, сглаживание, группы точек, коридор впереди."""

import math

import numpy as np


def scan_to_base(msg, laser_x, laser_yaw):
    """Перевести скан в точки (x, y) от оси колёс, негодные дальности отбросить."""
    r = np.asarray(msg.ranges, dtype=float)
    a = msg.angle_min + msg.angle_increment * np.arange(r.size)
    ok = np.isfinite(r) & (r >= msg.range_min) & (r <= msg.range_max)
    r, a = r[ok], a[ok]
    lx, ly = r * np.cos(a), r * np.sin(a)
    c, s = math.cos(laser_yaw), math.sin(laser_yaw)
    return np.column_stack((laser_x + c * lx - s * ly, s * lx + c * ly))


def smooth_scan(scan_xy, cfg):
    """Сгладить дальности медианой по соседним лучам."""
    if scan_xy is None or cfg.median_window < 3 or len(scan_xy) < cfg.median_window:
        return scan_xy
    dx, dy = scan_xy[:, 0] - cfg.lidar_x, scan_xy[:, 1]
    r = np.hypot(dx, dy)
    half = cfg.median_window // 2
    # Скан круговой: рядом с первым лучом лежат последние.
    median = np.median([np.roll(r, k) for k in range(-half, half + 1)], axis=0)
    scale = median / np.maximum(r, 1e-9)
    return np.column_stack((cfg.lidar_x + dx * scale, dy * scale))


def split_clusters(scan_xy, cfg):
    """Разбить скан на группы соседних точек и оставить те, что не больше блока."""
    if scan_xy is None or len(scan_xy) == 0:
        return []
    near = scan_xy[np.hypot(scan_xy[:, 0], scan_xy[:, 1]) <= cfg.max_range]
    if len(near) == 0:
        return []
    gaps = np.hypot(*(near[1:] - near[:-1]).T) > cfg.cluster_gap
    groups = np.split(near, np.nonzero(gaps)[0] + 1)
    # Начало и конец скана рядом, поэтому один предмет мог попасть в две группы.
    if len(groups) > 1 and np.hypot(*(groups[0][0] - groups[-1][-1])) <= cfg.cluster_gap:
        groups[0] = np.vstack((groups.pop(), groups[0]))
    result = []
    for g in groups:
        size = np.hypot(*(g.max(axis=0) - g.min(axis=0)))
        if len(g) >= cfg.min_cluster_points and size <= cfg.max_cluster_size:
            result.append(g)
    return result


def corridor_range(scan_xy, cfg):
    """Сколько от лидара до ближайшей точки в коридоре перед роботом, м."""
    if scan_xy is None or len(scan_xy) == 0:
        return math.inf
    ahead = scan_xy[(np.abs(scan_xy[:, 1]) <= cfg.corridor_half_width)
                    & (scan_xy[:, 0] >= cfg.corridor_front - 0.02)]
    if len(ahead) == 0:
        return math.inf
    return float(np.hypot(ahead[:, 0] - cfg.lidar_x, ahead[:, 1]).min())
