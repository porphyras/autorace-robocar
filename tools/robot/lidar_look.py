#!/usr/bin/env python3
"""Показать, что видит лидар: расстояния вокруг робота и блоки стройки."""
# lidar_look.py            — взять 20 сканов с /scan. Робот при этом стоит
# lidar_look.py scan.npz   — разобрать сохранённый скан ещё раз, ROS не нужен
# Настройки стройки берутся из race.yaml. Сканы сохраняются в /tmp/scan_ЧЧММСС.npz.
# Если робот стоит точно вдоль лент, а курс получился не ноль, значит, повёрнут сам лидар.
# Тогда этот угол в радианах надо прибавить к laser_yaw у mission и safety_gate в race.yaml.
import math
import os
import sys
import time

import numpy as np
from robocar_lidar import blocks, scan
from robocar_mission.construction import ConstructionConfig
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))


def config(*names):
    """Настройки стройки и поворот лидара. Чего нет в файлах, берётся по умолчанию."""
    values, yaw = {}, math.pi
    for name in names:
        with open(os.path.join(HERE, name)) as f:
            params = (yaml.safe_load(f).get('mission') or {}).get('ros__parameters', {})
        for key, value in params.items():
            if key.startswith('construction.'):
                values[key.split('.', 1)[1]] = value
        values.update(params.get('construction') or {})
        yaw = params.get('laser_yaw', yaw)
    return ConstructionConfig(**values), yaw


def to_base(ranges, angles, cfg, yaw):
    """Перевести скан в точки: x вперёд от оси колёс, y влево."""
    ok = np.isfinite(ranges) & (ranges > 0.05) & (ranges < 12.0)
    r, a = ranges[ok], angles[ok] + yaw
    return np.column_stack((cfg.lidar_x + r * np.cos(a), r * np.sin(a)))


def sector(points, cfg, degrees, half=3.0):
    """Расстояние от лидара в заданную сторону. 0 градусов — вперёд, 90 — влево."""
    x, y = points[:, 0] - cfg.lidar_x, points[:, 1]
    away = np.degrees(np.arctan2(y, x)) - degrees
    near = np.abs((away + 180) % 360 - 180) <= half
    return float(np.median(np.hypot(x, y)[near])) if near.any() else math.inf


def report(scans, angles, cfg, yaw):
    clouds = [to_base(r, angles, cfg, yaw) for r in scans]
    print('от центра лидара, м: ' + ', '.join(
        f'{name} {np.median([sector(p, cfg, deg) for p in clouds]):.3f}'
        for name, deg in (('вперёд', 0), ('влево', 90), ('назад', 180), ('вправо', -90))))
    front = [scan.corridor_range(p, cfg) for p in clouds]
    print(f'коридор защиты: ближайшая точка {min(front):.2f} м (останов ближе 0.35)')
    found = [blocks.find_blocks(scan.smooth_scan(p, cfg), cfg) for p in clouds]
    found = [item for item in found if item is not None]
    print(f'блоки стройки найдены в {len(found)} сканах из {len(clouds)}')
    if not found:
        groups = scan.split_clusters(
            scan.smooth_scan(clouds[-1], cfg), cfg)
        print('предметы размером с блок (вперёд, влево от оси колёс):')
        for g in groups:
            x, y = g.mean(axis=0)
            print(f'  {x:+.2f} {y:+.2f}, точек {len(g)}, '
                  f'размер {np.hypot(*(g.max(axis=0) - g.min(axis=0))):.2f}')
        return False
    sides = {item[1] for item in found}
    print('первый блок: ' + ' и '.join('слева' if s > 0 else 'справа' for s in sorted(sides)))
    x, y, th = np.median([item[0] for item in found], axis=0)
    print(f'от оси колёс до середины первого блока {-x:.2f} м, робот левее оси полосы на '
          f'{y:+.2f} м, курс к полосе {math.degrees(th):+.0f} градусов')
    s1, s2, o1, o2, o3 = np.median([item[2] for item in found], axis=0)
    print(f'шаги между блоками {s1:.2f} и {s2:.2f} м, смещения от оси {o1:.2f}, {o2:.2f}, '
          f'{o3:.2f} м')
    near = cfg.min_start_distance <= -x <= cfg.start_distance
    print('станция включится' if near else
          f'станция включится ближе: от {cfg.start_distance} до {cfg.min_start_distance} м')
    return True


def record(count=20, wait=10.0):
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import LaserScan
    rclpy.init()
    node = rclpy.create_node('lidar_look')
    scans = []
    node.create_subscription(LaserScan, '/scan', scans.append, qos_profile_sensor_data)
    end = time.monotonic() + wait
    while len(scans) < count and time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.2)
    node.destroy_node()
    rclpy.shutdown()
    if not scans:
        sys.exit('нет /scan: запустить robot_up.sh')
    size = len(scans[-1].ranges)
    same = [s for s in scans if len(s.ranges) == size]
    angles = same[-1].angle_min + same[-1].angle_increment * np.arange(size)
    print(f'сканов {len(scans)}, лучей {size}')
    return np.array([s.ranges for s in same], dtype=float), angles


def main():
    cfg, yaw = config('race.yaml')
    if len(sys.argv) > 1:
        data = np.load(sys.argv[1])
        scans, angles = data['ranges'], data['angles']
    else:
        scans, angles = record()
        path = time.strftime('/tmp/scan_%H%M%S.npz')
        np.savez_compressed(path, ranges=scans, angles=angles)
        print('сохранено:', path)
    report(scans, angles, cfg, yaw)


if __name__ == '__main__':
    main()
