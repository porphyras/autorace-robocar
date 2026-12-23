"""Проверить на записи frame_rec.py, где срабатывают шлагбаум и парковка.

Для каждого участка трассы печатает, на скольких кадрах найдены стоп-линия и стрела и где
начались бы станции GATE и PARKING. На прямой шлагбаума сравнивает расстояние до линии с
точным из Gazebo. Параметры берутся из --config, без него — по умолчанию.
"""

import argparse
import csv
from dataclasses import fields
import math
import os
import sys

import cv2
import numpy as np
from robocar_mission import gate, mission, parking
from robocar_perception import stop_line
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import track  # noqa: E402, I100

# Ближний край стоп-линии по оси x. Робот подъезжает к ней в сторону -x.
LINE_X = -0.624


def configs(path):
    """Прочитать параметры станций GATE и PARKING из robocar.yaml."""
    if not path:
        return gate.GateConfig(), parking.ParkingConfig()
    params = yaml.safe_load(open(path))['mission']['ros__parameters']
    out = []
    for cls, values in ((gate.GateConfig, params.get('gate', {})),
                        (parking.ParkingConfig, {k.split('.', 1)[1]: v for k, v in params.items()
                                                 if k.startswith('parking.')})):
        names = {f.name for f in fields(cls)}
        kwargs = {k: tuple(v) if isinstance(v, list) else v
                  for k, v in values.items() if k in names}
        out.append(cls(**kwargs))
    return out


def main():
    """Прогнать запись и напечатать таблицу."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('frames', help='каталог записи frame_rec.py')
    parser.add_argument('--config', help='robocar.yaml')
    parser.add_argument('--step', type=int, default=1, help='каждый N-й кадр')
    args = parser.parse_args()
    gcfg, pcfg = configs(args.config)
    rows = list(csv.DictReader(open(os.path.join(args.frames, 'frames.csv'))))[::args.step]
    station, park = gate.GateStation(gcfg), parking.Parking(pcfg, log=lambda text: None)
    stats, starts, errors = {}, [], []
    path, last = 0.0, None
    for r in rows:
        x, y, yaw = float(r['x']), float(r['y']), float(r['yaw'])
        ox, oy, t = float(r['ox']), float(r['oy']), float(r['t'])
        path += 0.0 if last is None else math.hypot(ox - last[0], oy - last[1])
        last = (ox, oy)
        image = cv2.imread(os.path.join(args.frames, f'{int(r["i"]):05d}.png'))
        where = track.section_of(x, y)
        row = stats.setdefault(where, {'кадров': 0, 'линия': 0, 'опущена': 0, 'поднята': 0})
        row['кадров'] += 1
        lines, state, _ = station.measure(image)
        near = [d for d in lines if d <= gcfg.start_distance]
        row['линия'] += bool(near)
        row['опущена'] += state == stop_line.CLOSED
        row['поднята'] += state == stop_line.OPEN
        if near and where == 'gate_straight' and abs(abs(yaw) - math.pi) < 0.3:
            camera = x + 0.06 * math.cos(yaw)
            errors.append(near[0] - (camera - LINE_X))
        obs = mission.Observation(now=t, x=ox, y=oy, yaw=float(r['oyaw']),
                                  speed=float(r['speed']), path=path, image=image,
                                  image_stamp=t)
        if station.should_start(obs):
            by = 'линия' if station.confirmed is not None else 'стрела'
            starts.append(('GATE', by, r['i'], where, x, y))
            station = gate.GateStation(gcfg)
        if park.should_start(obs):
            starts.append(('PARKING', 'край', r['i'], where, x, y))
            park = parking.Parking(pcfg, log=lambda text: None)
    print(f'{"участок":18s} кадров  линия<={gcfg.start_distance}  опущена  поднята')
    for where, row in sorted(stats.items()):
        print(f'{where:18s} {row["кадров"]:6d} {row["линия"]:12d} {row["опущена"]:8d} '
              f'{row["поднята"]:8d}')
    if errors:
        e = np.array(errors)
        low, high = np.percentile(e, 5), np.percentile(e, 95)
        print(f'дальность до линии на прямой шлагбаума: {len(e)} кадров, ошибка '
              f'{e.mean():+.3f} м (5..95 %: {low:+.3f}..{high:+.3f})')
    groups = {}
    for s in starts:
        groups.setdefault(s[:2] + (s[3],), []).append(s)
    for (name, by, where), items in sorted(groups.items()):
        first = items[0]
        print(f'начало {name} ({by}) на участке {where}: {len(items)} раз, первый кадр '
              f'{first[2]} ({first[4]:.2f}, {first[5]:.2f})')


if __name__ == '__main__':
    main()
