"""Записать, как робот ехал в симуляторе, и найти выезды за ленту."""

import argparse
import csv
import json
import os
import signal
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lanecheck  # noqa: E402, I100
import track as track_module  # noqa: E402

FIELDS = ('t', 'x', 'y', 'z', 'roll', 'pitch', 'yaw')
USAGE = """
Вживую:   python3 lane_monitor.py --out /ws/trials/run1 --duration 120
Из файла: python3 lane_monitor.py --csv /ws/trials/run1/traj.csv
Код возврата 1, если был выезд за ленту.
"""


def record(args, track):
    """Записывать позы, пока не выйдет время, не закончится круг или не нажмут Ctrl+C."""
    from gt_pose import GroundTruth

    rows = []
    state = {'out': False, 'stop': False}

    def on_pose(*pose):
        rows.append(pose)

    def on_signal(*_):
        state['stop'] = True

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    source = GroundTruth(on_pose)
    if source.wait() is None:
        raise SystemExit('нет позы: симулятор не запущен или другой GZ_PARTITION/GZ_IP')
    start = rows[0][0]
    checked = 0
    print(f'[{start:8.2f}] запись начата', flush=True)
    while not state['stop']:
        time.sleep(0.2)
        count = len(rows)
        if count == checked:
            continue
        t, x, y, _, _, _, yaw = rows[count - 1]
        rule, _ = lanecheck.wheel_margins(track, x, y, yaw)
        out = bool((rule < 0).any())
        if out != state['out'] and not args.quiet:
            what = 'ВЫЕЗД за ленту' if out else 'вернулся в полосу'
            print(f'[{t:8.2f}] {what}: ({x:+.3f}, {y:+.3f}) {track.section(x, y)}', flush=True)
        state['out'] = out
        checked = count
        if args.duration and t - start >= args.duration:
            break
        if out and args.stop_on_exit:
            break
        if args.laps and count > 100:
            data = np.array(rows[:count])
            result = lanecheck.analyze(track, data[:, 0], data[:, 1], data[:, 2], data[:, 6])
            if len(result.laps) >= args.laps:
                break
    source.close()
    return np.array(rows)


def draw(track, data, result, path, scale=0.25):
    """Нарисовать путь робота на карте трассы."""
    # Путь зелёный. Красный круг — выезд, жёлтый — колесо зашло за край частично.
    img = track.picture(scale)
    pts = np.array([track.to_pixel(x, y, scale) for x, y in data[::3, 1:3]], np.int32)
    for a, b in zip(pts[:-1], pts[1:]):
        if abs(a - b).max() < 40:
            cv2.line(img, tuple(a), tuple(b), (0, 220, 0), 1, cv2.LINE_AA)
    for e in result.events:
        color = (0, 0, 255) if e.kind == 'exit' else (0, 220, 255)
        cv2.circle(img, track.to_pixel(e.x, e.y, scale), 6, color, 2)
    cv2.imwrite(path, img)


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=USAGE,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', help='каталог для traj.csv, report.txt, report.json, map.png')
    parser.add_argument('--csv', help='разобрать готовую траекторию вместо записи')
    parser.add_argument('--duration', type=float, default=0.0,
                        help='длительность записи по часам симуляции, с (0 — до сигнала)')
    parser.add_argument('--laps', type=int, default=0, help='остановиться после N кругов')
    parser.add_argument('--stop-on-exit', action='store_true',
                        help='закончить запись при первом выезде')
    parser.add_argument('--allow-parking', action='store_true',
                        help='считать клетки парковки и въезд в них разрешённой областью')
    parser.add_argument('--meshes', help='каталог с surface-02.stl и surface-03.stl')
    parser.add_argument('--quiet', action='store_true', help='не печатать события по ходу')
    args = parser.parse_args()

    track = track_module.load_track(args.meshes, args.allow_parking)
    if args.csv:
        with open(args.csv) as source:
            data = np.array([[float(row[k]) for k in FIELDS] for row in csv.DictReader(source)])
    else:
        data = record(args, track)
    if len(data) < 2:
        raise SystemExit('траектория пуста')
    result = lanecheck.analyze(track, data[:, 0], data[:, 1], data[:, 2], data[:, 6])
    report = lanecheck.format_report(result, os.path.basename(args.out or args.csv or ''))
    print(report, end='')
    if args.out:
        os.makedirs(args.out, exist_ok=True)
        if not args.csv:
            with open(os.path.join(args.out, 'traj.csv'), 'w', newline='') as target:
                writer = csv.writer(target)
                writer.writerow(FIELDS + ('margin', 'margin_strict', 'section'))
                for row, rule, strict in zip(data, result.rule_margin, result.strict_margin):
                    writer.writerow([f'{v:.4f}' for v in row] + [f'{rule:.4f}', f'{strict:.4f}',
                                                                 track.section(row[1], row[2])])
        with open(os.path.join(args.out, 'report.txt'), 'w') as target:
            target.write(report)
        with open(os.path.join(args.out, 'report.json'), 'w') as target:
            json.dump(lanecheck.to_dict(result), target, ensure_ascii=False, indent=1)
        draw(track, data, result, os.path.join(args.out, 'map.png'))
    return 1 if result.exits else 0


if __name__ == '__main__':
    sys.exit(main())
