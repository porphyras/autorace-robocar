"""Тесты проверки полосы на маленькой нарисованной трассе, без симулятора."""

import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lanecheck  # noqa: E402, I100
import track as track_module  # noqa: E402

TAPE = 0.03


def box(x0, y0, x1, y1):
    return [[[x0, y0], [x1, y0], [x1, y1]], [[x0, y0], [x1, y1], [x0, y1]]]


def ring(x0, y0, x1, y1, gaps=()):
    """Прямоугольная рамка из ленты. gaps — разрывы (x_from, x_to) в нижней стороне."""
    parts = box(x0, y1 - TAPE, x1, y1) + box(x0, y0, x0 + TAPE, y1) + box(x1 - TAPE, y0, x1, y1)
    edges = [x0] + [v for gap in gaps for v in gap] + [x1]
    for a, b in zip(edges[::2], edges[1::2]):
        parts += box(a, y0, b, y0 + TAPE)
    return parts


@pytest.fixture(scope='module')
def track():
    # Белая рамка 4 x 3 м снаружи, жёлтая 2.6 x 1.6 м внутри, между ними полоса 0.67 м. Внизу
    # жёлтая лента пунктирная, а на самой полосе есть стрелка и стоп-линия.
    white = ring(-2.0, -1.5, 2.0, 1.5) + box(0.0, -1.2, 0.2, -1.1) + box(1.0, -1.45, 1.03, -0.85)
    yellow = ring(-1.3, -0.8, 1.3, 0.8, gaps=[(-0.6, -0.5), (-0.4, -0.3), (-0.2, -0.1)])
    yellow += box(0.5, -1.2, 0.6, -1.1)
    return track_module.build_track(np.array(white), np.array(yellow), start=(-1.0, -1.15),
                                    res=0.002, bounds=(-2.2, 2.2, -1.7, 1.7),
                                    sections=(('bottom', -2.2, 2.2, -1.7, -0.8),))


def test_margin_is_distance_to_outer_tape_edge(track):
    assert track.margin(0.0, -1.15) == pytest.approx(0.35, abs=0.003)
    # На белой ленте и сразу за ней.
    assert track.margin(0.0, -1.49) == pytest.approx(0.01, abs=0.003)
    assert track.margin(0.0, -1.52) == pytest.approx(-0.02, abs=0.003)
    # У жёлтой ленты внешний край с другой стороны, дальней от полосы.
    assert track.margin(1.0, -0.79) == pytest.approx(0.02, abs=0.003)
    assert track.margin(1.0, -0.74) == pytest.approx(-0.03, abs=0.003)


def test_dashed_boundary_is_closed_and_marks_are_ignored(track):
    # За пунктиром полосы уже нет, даже напротив разрыва.
    assert track.margin(-0.55, -0.74) == pytest.approx(-0.03, abs=0.003)
    assert track.margin(-0.55, -0.785) > 0
    # Стрелка и стоп-линия границей не считаются.
    assert track.margin(0.1, -1.15) == pytest.approx(0.35, abs=0.003)
    assert track.margin(1.015, -1.15) == pytest.approx(0.35, abs=0.003)
    assert track.section(0.0, -1.0) == 'bottom' and track.section(0.0, 0.0) == 'other'


def test_wheel_on_tape_is_allowed_and_fully_beyond_is_exit(track):
    # Робот едет по +x, справа белая лента от y = -1.5 до -1.47. Колесо в 0.0969 м от середины
    # робота, пятно контакта 22 мм.
    rule, strict = lanecheck.wheel_margins(track, 0.0, -1.385, 0.0)
    assert rule.min() > 0 and strict.min() > 0  # колесо на ленте
    rule, strict = lanecheck.wheel_margins(track, 0.0, -1.40, 0.0)
    assert rule.min() > 0 > strict.min()  # край колеса за лентой, пятно ещё на ней
    rule, strict = lanecheck.wheel_margins(track, 0.0, -1.43, 0.0)
    assert rule.min() < 0  # пятно контакта целиком за внешним краем
    assert rule[1] < 0 < rule[0]  # именно правое колесо


def test_report_finds_exit_place_time_and_speed(track):
    t = np.arange(0.0, 10.0, 0.05)
    x = -1.0 + 0.2 * t
    # С 4-й по 6-ю секунду робот уходит вправо за ленту и возвращается.
    y = -1.15 - 0.30 * np.clip(1 - np.abs(t - 5.0), 0, 1)
    yaw = np.zeros_like(t)
    result = lanecheck.analyze(track, t, x, y, yaw)
    assert len(result.exits) == 1
    event = result.exits[0]
    assert event.wheel == 'right' and event.section == 'bottom'
    assert 4.0 < event.t0 < 5.0 < event.t1 < 6.0
    assert event.x == pytest.approx(0.0, abs=0.02)
    assert event.depth == pytest.approx(0.30 + 0.0969 - 0.011 - 0.35, abs=0.004)
    assert 0.2 <= result.speed < 0.25
    assert result.rule < 0
    report = lanecheck.format_report(result)
    assert 'ВЫЕЗД' in report and 'bottom' in report
    assert lanecheck.to_dict(result)['exits'] == 1


def test_clean_run_and_teleport_do_not_count(track):
    t = np.arange(0.0, 10.0, 0.05)
    x = np.where(t < 5, -1.0 + 0.2 * t, 0.5 + 0.2 * (t - 5))  # телепорт на 0.5 м
    result = lanecheck.analyze(track, t, x, np.full_like(t, -1.15), np.zeros_like(t))
    assert not result.events and result.jumps == 1
    assert result.path == pytest.approx(0.2 * 10 - 0.2 * 0.05 * 2, abs=0.02)
    assert result.rule == pytest.approx(0.35 - 0.0969 + 0.011, abs=0.004)
    assert result.strict == pytest.approx(0.35 - 0.0969 - 0.011, abs=0.004)
    assert math.isfinite(result.time) and 'без выездов' in lanecheck.format_report(result)


def test_rear_support_counts_as_wheel(track):
    # Робот стоит поперёк полосы носом к жёлтой рамке, задняя опора за белой лентой.
    rule, _ = lanecheck.wheel_margins(track, 0.0, -1.35, math.pi / 2)
    assert rule[2] < 0 < min(rule[0], rule[1])


def test_lap_is_counted_from_start_line():
    # Трасса здесь не нужна: круг считается по пересечению линии старта x = -1.42.
    class Flat:

        def margin(self, x, y):
            return np.full(np.shape(x), 0.3)

        def section(self, x, y):
            return 'ring'

    t = np.arange(0.0, 130.0, 0.05)
    angle = -math.pi / 2 + 2 * math.pi * np.clip(t - 2.0, 0, None) / 100.0
    x, y = lanecheck.START_X + 2.0 * np.cos(angle), 0.26 + 2.0 * np.sin(angle)
    result = lanecheck.analyze(Flat(), t, x, y, angle + math.pi / 2)
    assert len(result.laps) == 1
    seconds, length = result.laps[0]
    assert seconds == pytest.approx(100.0, abs=0.5)
    assert length == pytest.approx(4 * math.pi, rel=0.01)
