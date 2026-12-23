import math

import numpy as np
import pytest
from robocar_lidar import barrier, blocks, parking_cells, scan

LIDAR_X = -0.130
CFG = blocks.BlocksConfig(block_spacing=0.38, block_offset=0.21, layout_sigma=0.03,
                          step_sigma=0.055)


def cast(boxes, pose=(0.0, 0.0, 0.0), rays=720):
    """Скан прямоугольников (x0, x1, y0, y1): точки относительно робота."""
    x, y, th = pose
    ox, oy = x + LIDAR_X * math.cos(th), y + LIDAR_X * math.sin(th)
    points = []
    for a in np.linspace(-math.pi, math.pi, rays, endpoint=False):
        dx, dy = math.cos(a + th), math.sin(a + th)
        best = math.inf
        for x0, x1, y0, y1 in boxes:
            tx = sorted(((x0 - ox) / (dx or 1e-12), (x1 - ox) / (dx or 1e-12)))
            ty = sorted(((y0 - oy) / (dy or 1e-12), (y1 - oy) / (dy or 1e-12)))
            enter, leave = max(tx[0], ty[0]), min(tx[1], ty[1])
            if 0 < enter <= leave:
                best = min(best, enter)
        if best < 5:
            points.append((LIDAR_X + best * math.cos(a), best * math.sin(a)))
    return np.array(points).reshape(-1, 2)


def block(x, y):
    return x - 0.0425, x + 0.0425, y - 0.09, y + 0.09


@pytest.mark.parametrize('side', [1, -1])
@pytest.mark.parametrize('steps', [(0.49, 0.49), (0.43, 0.52)])
def test_blocks_position_and_layout_are_measured(side, steps):
    first, second = steps
    boxes = [block(0, side * 0.21), block(first, -side * 0.21),
             block(first + second, side * 0.21)]
    pose, found_side, layout = blocks.find_blocks(cast(boxes, (-0.7, 0.05, 0.1)), CFG)
    assert found_side == side
    assert pose == pytest.approx((-0.7, 0.05, 0.1), abs=0.04)
    assert layout[0] == pytest.approx(first, abs=0.03)


def test_wall_is_not_blocks():
    assert blocks.find_blocks(cast([(0.6, 0.7, -2.0, 2.0)]), CFG) is None


def test_corridor_sees_only_what_is_ahead():
    assert scan.corridor_range(cast([(0.5, 0.6, -0.1, 0.1)]), CFG) \
        == pytest.approx(0.63, abs=0.01)
    assert scan.corridor_range(cast([(0.5, 0.6, 0.2, 0.4)]), CFG) == math.inf


def test_barrier_flag_is_narrow():
    cfg = barrier.BarrierConfig()
    x, y = barrier.find_flag(cast([(0.8, 0.81, -0.02, 0.03)]), cfg)
    assert (x, y) == pytest.approx((0.8, 0.005), abs=0.02)
    # Человек или стена шире таблички.
    assert barrier.find_flag(cast([(0.8, 0.9, -0.15, 0.15)]), cfg) is None


def test_points_in_parking_cell():
    points = cast([(0.5, 0.62, 0.6, 0.78)])
    assert parking_cells.cell_points(points, 0.3, 0.8, (0.5, 1.0)) >= 5
    assert parking_cells.cell_points(points, -0.3, 0.3, (0.5, 1.0)) == 0
