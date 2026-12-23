"""Проверить, выправится ли робот, если поставить его на полосу криво."""

import argparse
import math
import os
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gt_pose import GroundTruth  # noqa: E402, I100
import lanecheck  # noqa: E402
import track as track_module  # noqa: E402

USAGE = """
Стек (robocar_lane, start_state CRUISE) уже должен ехать; блоки стройки убрать, шлагбаум
открыть. Опорная траектория — traj.csv чистого круга, записанного lane_monitor.py.

  python3 perturb.py /ws/trials/lap1/traj.csv --out /ws/trials/perturb.csv
"""
# Куда ставить робота: сколько метров проехать от линии старта.
POINTS = (('start_straight', 1.0), ('turn_1_in', 3.3), ('turn_1_mid', 3.9), ('bumps_in', 4.9),
          ('bump_1', 5.45), ('turn_2_in', 6.9), ('zigzag_in', 8.0), ('zigzag_mid', 8.7),
          ('zigzag_out', 9.3), ('construction', 10.2), ('left_straight', 11.5),
          ('turn_4_out', 12.9), ('parking', 14.0), ('hairpin_1_mid', 15.6),
          ('hairpin_1_out', 16.6), ('gate', 17.9), ('hairpin_2_in', 18.6), ('hairpin_2_mid', 19.2))
# Робот сдвинут и повёрнут в одну сторону, то есть уезжает от середины полосы. +1 — влево,
# -1 — вправо.
CASES = (('left', 1), ('right', -1))


def teleport(x, y, yaw, world='autorace_2026', model='robocar'):
    request = (f'name: "{model}", position: {{x: {x:.4f}, y: {y:.4f}, z: 0.043}}, '
               f'orientation: {{z: {math.sin(yaw / 2):.6f}, w: {math.cos(yaw / 2):.6f}}}')
    subprocess.run(['gz', 'service', '-s', f'/world/{world}/set_pose', '--reqtype',
                    'gz.msgs.Pose', '--reptype', 'gz.msgs.Boolean', '--timeout', '3000',
                    '--req', request], capture_output=True, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=USAGE,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('reference', help='traj.csv чистого круга от линии старта')
    parser.add_argument('--out', help='куда записать таблицу опытов (csv)')
    parser.add_argument('--seconds', type=float, default=6.0, help='длительность опыта, с')
    parser.add_argument('--yaw', type=float, default=0.35, help='разворот от курса, рад')
    parser.add_argument('--shift', type=float, default=0.5,
                        help='сдвиг в долях штатного запаса до края в этой точке')
    parser.add_argument('--only', help='имена точек через запятую')
    args = parser.parse_args()

    ref = np.genfromtxt(args.reference, delimiter=',', names=True, dtype=None, encoding='utf-8')
    x, y, yaw, strict = ref['x'], ref['y'], ref['yaw'], ref['margin_strict']
    path = np.r_[0.0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    track = track_module.load_track()
    poses = []
    source = GroundTruth(lambda *pose: poses.append(pose))
    if source.wait() is None:
        raise SystemExit('нет позы: симулятор не запущен')
    lines = ['point,case,shift_mm,margin_mm,strict_mm,exits,touches,end_strict_mm,path_m']
    print(lines[0])
    worst = []
    for name, distance in POINTS:
        if args.only and name not in args.only.split(','):
            continue
        i = int(np.searchsorted(path, distance))
        shift = args.shift * max(0.04, float(strict[max(0, i - 30):i + 30].min()))
        for label, side in CASES:
            teleport(x[i] - math.sin(yaw[i]) * shift * side,
                     y[i] + math.cos(yaw[i]) * shift * side, yaw[i] + args.yaw * side)
            time.sleep(0.3)
            first, start = len(poses), poses[-1][0]
            while poses[-1][0] - start < args.seconds:
                time.sleep(0.1)
            data = np.array(poses[first:])
            result = lanecheck.analyze(track, data[:, 0], data[:, 1], data[:, 2], data[:, 6])
            lines.append(f'{name},{label},{shift * 1000:.0f},{result.rule * 1000:.0f},'
                         f'{result.strict * 1000:.0f},{len(result.exits)},{len(result.touches)},'
                         f'{result.strict_margin[-1] * 1000:.0f},{result.path:.2f}')
            print(lines[-1], flush=True)
            worst.append((result.rule, result.strict, len(result.exits), len(result.touches)))
    source.close()
    worst = np.array(worst)
    print(f'опытов {len(worst)}: выездов {int(worst[:, 2].sum())}, '
          f'заступов {int(worst[:, 3].sum())}, '
          f'минимальный запас {worst[:, 0].min() * 1000:.0f} мм, '
          f'строгий {worst[:, 1].min() * 1000:.0f} мм')
    if args.out:
        with open(args.out, 'w') as target:
            target.write('\n'.join(lines) + '\n')
    return 1 if worst[:, 2].sum() else 0


if __name__ == '__main__':
    sys.exit(main())
