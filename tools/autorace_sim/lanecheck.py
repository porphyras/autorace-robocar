"""Проверить путь робота: выезды за ленту, запас до края, время и скорость."""

from dataclasses import dataclass, field
import math

import numpy as np

# Где робот касается пола, в base_link: (имя, x, y, половина ширины пятна контакта).
WHEELS = (
    ('left', 0.0, 0.0969, 0.011),
    ('right', 0.0, -0.0969, 0.011),
    ('rear', -0.168, 0.0, 0.0),
)
START_X = -1.42


@dataclass
class Event:
    """Случай, когда колесо оказалось за краем ленты."""

    kind: str  # 'exit' — колесо целиком за лентой, 'touch' — частично
    wheel: str
    t0: float
    t1: float
    x: float
    y: float
    depth: float
    section: str


@dataclass
class Visit:
    """Один проезд участка."""

    section: str
    t0: float
    t1: float
    path: float = 0.0
    rule: float = math.inf
    strict: float = math.inf
    exits: int = 0
    touches: int = 0

    @property
    def speed(self):
        return self.path / (self.t1 - self.t0) if self.t1 > self.t0 else 0.0


@dataclass
class Result:
    time: float = 0.0
    path: float = 0.0
    rule: float = math.inf
    strict: float = math.inf
    visits: list = field(default_factory=list)
    events: list = field(default_factory=list)
    laps: list = field(default_factory=list)
    jumps: int = 0
    rule_margin: np.ndarray = None
    strict_margin: np.ndarray = None

    @property
    def speed(self):
        return self.path / self.time if self.time > 0 else 0.0

    @property
    def exits(self):
        return [e for e in self.events if e.kind == 'exit']

    @property
    def touches(self):
        return [e for e in self.events if e.kind == 'touch']


def wheel_margins(track, x, y, yaw, wheels=WHEELS):
    """Сколько каждому колесу осталось до края ленты: (rule, strict)."""
    # rule меньше нуля, когда колесо целиком за лентой. По регламенту это выезд.
    # strict меньше нуля, когда за край вышла хотя бы часть колеса.
    x, y, yaw = (np.atleast_1d(np.asarray(v, float)) for v in (x, y, yaw))
    c, s = np.cos(yaw), np.sin(yaw)
    rule, strict = [], []
    for _, wx, wy, half in wheels:
        parts = [track.margin(x + c * wx - s * (wy + d), y + s * wx + c * (wy + d))
                 for d in ((-half, 0.0, half) if half else (0.0,))]
        rule.append(np.max(parts, axis=0))
        strict.append(np.min(parts, axis=0))
    return np.array(rule), np.array(strict)


def intervals(flags):
    """Найти, где подряд идут True: пары [начало, конец)."""
    edges = np.flatnonzero(np.diff(np.r_[False, flags, False]))
    return list(zip(edges[::2], edges[1::2]))


def analyze(track, t, x, y, yaw, wheels=WHEELS, jump=0.15, moving=0.01):
    """Разобрать путь робота: время, x, y и курс в каждый момент."""
    t, x, y, yaw = (np.asarray(v, float) for v in (t, x, y, yaw))
    result = Result()
    if t.size < 2:
        return result
    rule, strict = wheel_margins(track, x, y, yaw, wheels)
    result.rule_margin, result.strict_margin = rule.min(0), strict.min(0)
    step = np.hypot(np.diff(x), np.diff(y))
    dt = np.diff(t)
    # Если робота переставили или время пошло заново, путь в этом месте разрывается.
    cut = (step > jump) | (dt <= 0) | (dt > 1.0)
    result.jumps = int(cut.sum())
    step = np.where(cut, 0.0, step)
    dt = np.where(cut, 0.0, dt)
    speed = np.zeros(t.size)
    # Скорость считается за 0.25 с в обе стороны, чтобы дрожание позы не казалось движением.
    w = max(1, int(round(0.25 / max(np.median(dt[dt > 0]) if (dt > 0).any() else 0.02, 1e-3))))
    cs, ct = np.r_[0.0, np.cumsum(step)], np.r_[0.0, np.cumsum(dt)]
    lo, hi = np.maximum(np.arange(t.size) - w, 0), np.minimum(np.arange(t.size) + w, t.size - 1)
    span = ct[hi] - ct[lo]
    speed[span > 0] = (cs[hi] - cs[lo])[span > 0] / span[span > 0]
    go = speed > moving
    result.path = float(step.sum())
    result.time = float(dt[go[1:] | go[:-1]].sum())
    result.rule, result.strict = float(result.rule_margin.min()), float(result.strict_margin.min())

    sections = [track.section(px, py) for px, py in zip(x, y)]
    starts = [0] + [i for i in range(1, t.size) if sections[i] != sections[i - 1] or cut[i - 1]]
    for a, b in zip(starts, starts[1:] + [t.size]):
        result.visits.append(Visit(sections[a], t[a], t[b - 1], float(step[a:b - 1].sum()),
                                   float(result.rule_margin[a:b].min()),
                                   float(result.strict_margin[a:b].min())))

    for index, (name, *_) in enumerate(wheels):
        for kind, values in (('exit', rule[index]), ('touch', strict[index])):
            for a, b in intervals(values < 0):
                if kind == 'touch' and (rule[index][a:b] < 0).any():
                    continue  # это уже записано как выезд
                worst = a + int(np.argmin(values[a:b]))
                result.events.append(Event(kind, name, float(t[a]), float(t[b - 1]),
                                           float(x[worst]), float(y[worst]),
                                           float(-values[worst]), sections[worst]))
    result.events.sort(key=lambda e: e.t0)
    for event in result.events:
        for visit in result.visits:
            if visit.t0 <= event.t0 <= visit.t1 and visit.section == event.section:
                if event.kind == 'exit':
                    visit.exits += 1
                else:
                    visit.touches += 1
                break

    # Круг считается от линии старта до неё же. Если запись началась на самой линии, первый
    # круг идёт от начала движения.
    travelled = np.r_[0.0, np.cumsum(step)]
    last = None
    if abs(x[0] - START_X) < 0.05 and y[0] < -1.40 and go.any():
        last = int(np.argmax(go))
    for i in range(1, t.size):
        if x[i - 1] < START_X <= x[i] and y[i] < -1.40 and not cut[i - 1]:
            if last is not None and travelled[i] - travelled[last] > 10.0:
                result.laps.append((float(t[i] - t[last]), float(travelled[i] - travelled[last])))
                last = i
            elif last is None or travelled[i] - travelled[last] > 1.0:
                last = i
    return result


def by_section(result):
    """Сводка по участкам: худший запас и средняя скорость."""
    table = {}
    for v in result.visits:
        row = table.setdefault(v.section, {'section': v.section, 'visits': 0, 'time': 0.0,
                                           'path': 0.0, 'rule': math.inf, 'strict': math.inf,
                                           'exits': 0, 'touches': 0})
        row['visits'] += 1
        row['time'] += v.t1 - v.t0
        row['path'] += v.path
        row['rule'] = min(row['rule'], v.rule)
        row['strict'] = min(row['strict'], v.strict)
        row['exits'] += v.exits
        row['touches'] += v.touches
    for row in table.values():
        row['speed'] = row['path'] / row['time'] if row['time'] > 0 else 0.0
    return list(table.values())


def mm(value):
    return f'{value * 1000:+.0f}' if math.isfinite(value) else '-'


def format_report(result, title=''):
    """Собрать отчёт текстом."""
    exits, touches = result.exits, result.touches
    lines = [f'Проверка полосы {title}'.rstrip(),
             f'итог: {"ВЫЕЗД ЗА ЛЕНТУ" if exits else "без выездов"}; '
             f'выездов {len(exits)}, заступов колеса за край {len(touches)}',
             f'время движения {result.time:.1f} с, путь {result.path:.2f} м, '
             f'средняя скорость {result.speed:.3f} м/с',
             f'минимальный запас: по регламенту {mm(result.rule)} мм '
             f'(пятно контакта целиком внутри края), строгий {mm(result.strict)} мм '
             f'(всё колесо внутри края)']
    for seconds, length in result.laps:
        lines.append(f'круг: {seconds:.1f} с, {length:.2f} м, {length / seconds:.3f} м/с')
    if result.jumps:
        lines.append(f'разрывов траектории (телепорт): {result.jumps}')
    lines.append('')
    lines.append(f'{"участок":18} {"раз":>3} {"время,с":>8} {"путь,м":>7} {"м/с":>6} '
                 f'{"запас,мм":>9} {"строгий":>8} {"выезды":>6} {"заступы":>7}')
    for row in by_section(result):
        lines.append(f'{row["section"]:18} {row["visits"]:3d} {row["time"]:8.1f} '
                     f'{row["path"]:7.2f} {row["speed"]:6.3f} {mm(row["rule"]):>9} '
                     f'{mm(row["strict"]):>8} {row["exits"]:6d} {row["touches"]:7d}')
    if result.events:
        lines.append('')
        lines.append('события (время симуляции, место — ведущая ось):')
    for e in result.events:
        kind = 'ВЫЕЗД ' if e.kind == 'exit' else 'заступ'
        lines.append(f'  {kind} {e.t0:8.2f}–{e.t1:8.2f} с  {e.wheel:5} колесо  '
                     f'({e.x:+.3f}, {e.y:+.3f})  за край на {e.depth * 1000:.0f} мм  '
                     f'{e.section}')
    return '\n'.join(lines) + '\n'


def to_dict(result):
    return {
        'time': result.time, 'path': result.path, 'speed': result.speed,
        'margin_rule': result.rule, 'margin_strict': result.strict,
        'exits': len(result.exits), 'touches': len(result.touches),
        'laps': [{'time': s, 'path': p} for s, p in result.laps],
        'sections': by_section(result),
        'events': [vars(e) for e in result.events],
    }
