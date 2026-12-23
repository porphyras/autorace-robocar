import math

import pytest
from robocar_safety import gate

LIMITS = gate.Limits()
NOW = 10.0


def reason(**kwargs):
    values = {'now': NOW, 'frame_stamp': NOW - 0.1, 'scan_stamp': NOW - 0.1,
              'front_min': 1.0, 'command_time': NOW - 0.05, 'command': (0.2, 0.1),
              'limits': LIMITS}
    values.update(kwargs)
    return gate.stop_reason(**values)


def test_all_fresh_passes():
    assert reason() == ''


@pytest.mark.parametrize('kwargs, expected', [
    ({'frame_stamp': None}, gate.CAMERA_MISSING),
    ({'frame_stamp': NOW - 0.41}, gate.CAMERA_STALE),
    ({'frame_stamp': NOW + 1.0}, gate.CAMERA_STALE),
    ({'scan_stamp': None}, gate.SCAN_STALE),
    ({'scan_stamp': NOW - 0.6}, gate.SCAN_STALE),
    ({'front_min': 0.34}, gate.OBSTACLE),
    ({'command_time': None}, gate.COMMAND_TIMEOUT),
    ({'command_time': NOW - 0.31}, gate.COMMAND_TIMEOUT),
    ({'command': (math.nan, 0.0)}, gate.NON_FINITE),
    ({'command': (0.1, math.inf)}, gate.NON_FINITE),
])
def test_each_reason(kwargs, expected):
    assert reason(**kwargs) == expected


def test_frame_age_boundary():
    assert reason(frame_stamp=NOW - 0.399) == ''
    assert reason(frame_stamp=NOW - 0.401) == gate.CAMERA_STALE


def test_camera_has_priority_over_obstacle():
    assert reason(frame_stamp=NOW - 1.0, front_min=0.1) == gate.CAMERA_STALE


def scan(ranges):
    n = len(ranges)
    return {'ranges': ranges, 'angle_min': -math.pi, 'angle_increment': 2 * math.pi / n,
            'range_min': 0.05, 'range_max': 12.0}


GEOMETRY = {'laser_x': -0.130, 'laser_yaw': math.pi, 'front_x': 0.066, 'half_width': 0.14}


def index_of(angle, n=720):
    return round((angle + math.pi) / (2 * math.pi / n)) % n


def test_obstacle_straight_ahead_is_in_corridor():
    ranges = [5.0] * 720
    ranges[index_of(-math.pi)] = 0.30  # лидар повёрнут, его угол pi — это вперёд
    ranges[index_of(0.0)] = 0.10       # сзади робота
    assert gate.corridor_min_range(**scan(ranges), **GEOMETRY) == pytest.approx(0.30)


def test_block_beside_robot_is_outside_corridor():
    # Блок стройки стоит сбоку: 0.25 м вперёд от лидара и 0.20 м влево.
    x, y = 0.25, 0.20
    lx, ly = -x, -y  # лидар повёрнут на pi
    ranges = [5.0] * 720
    ranges[index_of(math.atan2(ly, lx))] = math.hypot(lx, ly)
    assert gate.corridor_min_range(**scan(ranges), **GEOMETRY) == 5.0


def test_points_behind_front_edge_are_ignored():
    ranges = [5.0] * 720
    ranges[index_of(-math.pi)] = 0.15  # x = 0.02, это позади переднего края
    assert gate.corridor_min_range(**scan(ranges), **GEOMETRY) == 5.0


def test_invalid_ranges_are_ignored():
    ranges = [math.inf] * 720
    ranges[index_of(-math.pi)] = 0.01  # ближе, чем лидар умеет мерить
    ranges[index_of(-math.pi) + 1] = math.nan
    assert gate.corridor_min_range(**scan(ranges), **GEOMETRY) == math.inf


def test_bad_limits_rejected():
    with pytest.raises(ValueError):
        gate.Limits(max_frame_age=0.0).validate()
