"""Судья для симулятора: проводит полный круг и считает очки по регламенту.

Переключает светофор со случайными паузами и поднимает шлагбаум через --gate-delay секунд
после того, как робот перед ним встал. Положение робота берёт точное, из Gazebo.
Запускать в контейнере после source /ws/env.sh, когда узлы работают и робот стоит на старте:

    python3 tools/autorace_sim/lap_judge.py --out /ws/trials/lap1
"""

import argparse
import json
import math
import os
import random
import re
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gt_pose  # noqa: E402
import lanecheck  # noqa: E402
import track as track_module  # noqa: E402

LIMIT = 240.0
GATE1_X = -1.26                 # первый створ, начало зоны разгона
BRAKE_X = (1.12, 1.48)          # зона торможения по x
START_LANE_Y = (-2.065, -1.415)
FINISH_X = -1.42                # середина клетчатой стартовой полосы
BUMPS = ((2.10, -0.47), (2.10, 0.21))
BUMP_HALF = 0.31
BAYS = {'left': (-1.48, -0.962), 'right': (-0.94, -0.422)}
BAY_Y = (0.478, 1.158)
LINE_X = -0.62                  # ближняя кромка стоп-линии (едем по -x)
GATE_LANE_Y = (-1.081, -0.681)
BOOM = (-1.027, -1.013, -1.015, -0.65)
BLOCK = (0.085, 0.180)
FRONT, REAR, HALF = 0.066, -0.213, 0.108


def gz_pose(name, tries=5):
    # Под нагрузкой gz model иногда не отвечает, тогда надо повторить.
    for _ in range(tries):
        out = subprocess.run(['gz', 'model', '-m', name, '-p'], capture_output=True,
                             text=True).stdout
        nums = re.findall(r'\[([-\d.e]+) ([-\d.e]+) ([-\d.e]+)\]', out)
        if nums:
            return tuple(float(v) for v in nums[0])
        time.sleep(0.5)
    return None


def track_control(*args):
    for _ in range(3):
        r = subprocess.run(['ros2', 'run', 'referee_console', 'sim_track_control', *args],
                           capture_output=True, text=True)
        if r.returncode == 0:
            return True
    print('не удалось:', ' '.join(args), r.stderr[-200:], flush=True)
    return False


def body_points(x, y, yaw, step=0.01):
    """Точки по краю корпуса вместе с колёсами, в координатах трассы."""
    xs = np.arange(REAR, FRONT + 1e-9, step)
    ys = np.arange(-HALF, HALF + 1e-9, step)
    local = np.vstack([np.column_stack((xs, np.full_like(xs, -HALF))),
                       np.column_stack((xs, np.full_like(xs, HALF))),
                       np.column_stack((np.full_like(ys, REAR), ys)),
                       np.column_stack((np.full_like(ys, FRONT), ys))])
    c, s = math.cos(yaw), math.sin(yaw)
    return np.column_stack((x + c * local[:, 0] - s * local[:, 1],
                            y + s * local[:, 0] + c * local[:, 1]))


def rect_distance(points, x0, x1, y0, y1):
    """Расстояние от ближайшей точки до прямоугольника. 0 — касание или точка внутри."""
    dx = np.maximum(np.maximum(x0 - points[:, 0], points[:, 0] - x1), 0)
    dy = np.maximum(np.maximum(y0 - points[:, 1], points[:, 1] - y1), 0)
    return float(np.min(np.hypot(dx, dy)))


def still_intervals(t, x, y, min_time, speed=0.002):
    """Найти, когда робот стоял хотя бы min_time секунд."""
    out = []
    start = None
    for i in range(1, len(t)):
        dt = t[i] - t[i - 1]
        v = math.hypot(x[i] - x[i - 1], y[i] - y[i - 1]) / dt if dt > 0 else 0.0
        if v < speed:
            start = i - 1 if start is None else start
        else:
            if start is not None and t[i - 1] - t[start] >= min_time:
                out.append((start, i - 1))
            start = None
    if start is not None and t[-1] - t[start] >= min_time:
        out.append((start, len(t) - 1))
    return out


def score(data, t_green, t_gate_open, blocks_before, blocks_after, track):
    t, x, y, yaw = data[:, 0], data[:, 1], data[:, 2], data[:, 6]
    after = t >= t_green
    pts, notes = {}, []

    moved_before = np.hypot(x[~after] - x[0], y[~after] - y[0]).max() if (~after).any() else 0
    pts['светофор'] = 0 if moved_before > 0.01 else 5
    notes.append(f'светофор: сдвиг до зелёного {moved_before * 1000:.1f} мм')

    i_gate1 = np.flatnonzero(after & (x >= GATE1_X) & (y < -1.3))
    t_gate1 = t[i_gate1[0]] if len(i_gate1) else None
    brake = 0
    for a, b in still_intervals(t, x, y, 1.0):
        if t[a] < t_green:
            continue
        if BRAKE_X[0] <= x[a] <= BRAKE_X[1] and START_LANE_Y[0] < y[a] < START_LANE_Y[1]:
            brake = 4
            fast = t_gate1 is not None and t[a] - t_gate1 <= 12.0
            brake += 2 if fast else 0
            notes.append(f'торможение: ось x={x[a]:.3f}, стоял {t[b] - t[a]:.2f} с, '
                         f'от створа {t[a] - t_gate1:.2f} с')
            break
    pts['торможение'] = brake
    if not brake:
        notes.append('торможение: остановки в зоне не было')

    exits = lanecheck.analyze(track, t, x, y, yaw)
    bad = {e.section for e in exits.events if e.kind == 'exit'}
    bump_pts = 0
    for bx, by in BUMPS:
        cross = np.flatnonzero((np.abs(x - bx) <= BUMP_HALF) & (np.diff(np.sign(y - by),
                                                                         prepend=0) > 0))
        if len(cross) and 'bumps' not in bad:
            bump_pts += 2
    pts['неровности'] = bump_pts
    visited_zigzag = any(v.section == 'zigzag' for v in exits.visits)
    pts['зигзаг'] = 4 if visited_zigzag and 'zigzag' not in bad and \
        any(v.section == 'construction' for v in exits.visits) else 0

    con = 0
    for name, pose in blocks_before.items():
        if not name.startswith('work_block'):
            continue
        if pose is None:
            notes.append(f'{name}: поза из Gazebo не получена, блок не оценён')
            continue
        bx, by, bz = pose
        if bz < -0.5:
            continue  # блок убран с трассы
        moved = blocks_after.get(name) is None or \
            math.dist(blocks_after[name][:2], (bx, by)) > 0.002
        near = np.flatnonzero((np.abs(x - bx) < 0.5) & (np.abs(y - by) < 0.6))
        gap = min((rect_distance(body_points(x[i], y[i], yaw[i]), bx - BLOCK[0] / 2,
                                 bx + BLOCK[0] / 2, by - BLOCK[1] / 2, by + BLOCK[1] / 2)
                   for i in near), default=math.inf)
        passed = np.any((x < bx - 0.3) & (np.abs(y - 1.72) < 0.4) & after)
        ok = passed and gap > 0 and not moved
        con += 3 if ok else 0
        notes.append(f'{name}: пройден {bool(passed)}, зазор {gap * 1000:.0f} мм, '
                     f'сдвинут {moved}')
    pts['стройка'] = con

    park = 0
    t_park_end = None
    for a, b in still_intervals(t, x, y, 2.0):
        for side, (bx0, bx1) in BAYS.items():
            body = body_points(x[a], y[a], yaw[a])
            inside = np.all((body[:, 0] >= bx0) & (body[:, 0] <= bx1)
                            & (body[:, 1] >= BAY_Y[0]) & (body[:, 1] <= BAY_Y[1]))
            if inside:
                park = 7
                t_park_end = t[b]
                notes.append(f'парковка: клетка {side}, стоял {t[b] - t[a]:.2f} с, '
                             f'поза ({x[a]:.3f}, {y[a]:.3f})')
        if park:
            break
    # Выезд засчитан, если после стоянки робот сам доехал до прямой шлагбаума.
    gate_lane = (y > GATE_LANE_Y[0]) & (y < GATE_LANE_Y[1]) & (x > -1.3) & (x < 0.4)
    if park and np.any((t > t_park_end) & gate_lane):
        park += 2
    pts['парковка'] = park

    gate = 0
    closed = t < (t_gate_open if t_gate_open is not None else math.inf)
    in_lane = (y > GATE_LANE_Y[0]) & (y < GATE_LANE_Y[1])
    for a, b in still_intervals(t, x, y, 0.5):
        front = x[a] + FRONT * math.cos(yaw[a])
        if closed[a] and in_lane[a] and abs(abs(yaw[a]) - math.pi) < 0.5 \
                and LINE_X < front <= LINE_X + 0.40:
            gate = 4
            notes.append(f'шлагбаум: стоп, до линии {front - LINE_X:.3f} м')
            break
    hit = min((rect_distance(body_points(x[i], y[i], yaw[i]), *BOOM)
               for i in np.flatnonzero(closed & (np.abs(x + 1.02) < 0.4) & in_lane)),
              default=math.inf)
    passed_gate = np.any(~closed & in_lane & (x < -1.15))
    if passed_gate and hit > 0:
        gate += 4
    notes.append(f'шлагбаум: проехал {bool(passed_gate)}, зазор до опущенной стрелы '
                 f'{hit * 1000:.0f} мм')
    pts['шлагбаум'] = gate

    fin = 0
    t_finish = None
    after_gate = np.flatnonzero(after & (x < -1.15) & in_lane)
    if len(after_gate):
        k0 = after_gate[-1]
        cross = np.flatnonzero((np.arange(len(t)) > k0) & (x >= FINISH_X)
                               & (y > START_LANE_Y[0]) & (y < START_LANE_Y[1]))
        if len(cross):
            t_finish = t[cross[0]]
            fin = 3
            for a, b in still_intervals(t, x, y, 2.0):
                if t[a] > t_finish and x[a] > FINISH_X and 'start_straight' not in bad:
                    fin += 2
                    notes.append(f'финиш: остановка x={x[a]:.3f}, y={y[a]:.3f}')
                    break
    pts['финиш'] = fin
    lap = t_finish - t_green if t_finish is not None else None
    return pts, notes, lap, exits


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out', required=True)
    parser.add_argument('--timeout', type=float, default=300.0)
    parser.add_argument('--gate-delay', type=float, default=3.5)
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--stuck', type=float, default=25.0,
                        help='закончить, если робот стоит дольше этого (с)')
    args = parser.parse_args()
    rng = random.Random(args.seed)
    os.makedirs(args.out, exist_ok=True)
    track = track_module.load_track(None, allow_parking=True)

    samples = []
    source = gt_pose.GroundTruth(callback=lambda *p: samples.append(p))
    if source.wait() is None:
        raise SystemExit('нет позы из Gazebo')
    names = ('work_block_1', 'work_block_2', 'work_block_3', 'parking_marker')
    before = {n: gz_pose(n) for n in names}

    def sim_now():
        return samples[-1][0]

    def sleep_sim(seconds):
        end = sim_now() + seconds
        while sim_now() < end:
            time.sleep(0.02)

    track_control('gate', 'close')
    track_control('light', 'red')
    sleep_sim(rng.uniform(1.0, 3.0))
    track_control('light', 'yellow')
    sleep_sim(rng.uniform(2.0, 4.0))
    # Под нагрузкой команда выполняется несколько секунд, и свет переключается где-то посередине.
    # Поэтому время считается от её отправки, иначе честный старт выглядел бы фальстартом.
    t_green = sim_now()
    track_control('light', 'green')
    print(f'зелёный t={t_green:.2f}', flush=True)

    t_gate_open = None
    still_since = None
    t_done = None
    stuck_since = None
    while sim_now() - t_green < args.timeout:
        time.sleep(0.05)
        t, x, y = samples[-1][:3]
        recent = [s for s in samples[-40:] if s[0] > t - 0.5]
        v = math.dist(recent[0][1:3], (x, y)) / max(t - recent[0][0], 1e-3)
        near_gate = LINE_X - 0.1 < x < 0.4 and GATE_LANE_Y[0] < y < GATE_LANE_Y[1]
        if t_gate_open is None and near_gate and v < 0.002:
            still_since = still_since or t
            if t - still_since >= args.gate_delay:
                track_control('gate', 'open')
                t_gate_open = sim_now()
                print(f'стрела поднята t={t_gate_open:.2f}', flush=True)
        elif not (near_gate and v < 0.002):
            still_since = None
        on_start = START_LANE_Y[0] < y < START_LANE_Y[1] and -1.4 < x < 1.0
        if t_gate_open is not None and on_start and v < 0.002:
            t_done = t_done or t
            if t - t_done > 3.0:
                break
        else:
            t_done = None
        if v < 0.002 and not near_gate:
            stuck_since = stuck_since or t
            if t - stuck_since > args.stuck:
                print(f'робот стоит {args.stuck:.0f} с в ({x:.2f}, {y:.2f}) — конец', flush=True)
                break
        else:
            stuck_since = None

    after = {n: gz_pose(n) for n in names}
    source.close()
    data = np.array(samples)
    np.save(os.path.join(args.out, 'traj.npy'), data)
    pts, notes, lap, exits = score(data, t_green, t_gate_open, before, after, track)
    total = sum(pts.values())
    lines = [f'очки: {total} из 50']
    lines += [f'  {k}: {v}' for k, v in pts.items()]
    lines.append(f'время круга: {lap:.1f} с (лимит {LIMIT:.0f})' if lap is not None
                 else 'финиш не пересечён')
    lines.append(f'выездов: {len(exits.exits)}, заступов: {len(exits.touches)}, '
                 f'мин. запас по регламенту {exits.rule * 1000:.0f} мм')
    for e in exits.events:
        lines.append(f'  {e.kind} {e.wheel} {e.section} t={e.t0:.1f} глубина '
                     f'{e.depth * 1000:.0f} мм')
    lines += notes
    report = '\n'.join(lines) + '\n'
    print(report, end='')
    with open(os.path.join(args.out, 'judge.txt'), 'w') as f:
        f.write(report)
    with open(os.path.join(args.out, 'judge.json'), 'w') as f:
        json.dump({'points': pts, 'total': total, 'lap': lap, 'notes': notes,
                   'exits': len(exits.exits)}, f, ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
