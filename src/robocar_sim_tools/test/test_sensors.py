import math

import numpy as np
import pytest
from robocar_sim_tools.gz_pose import PoseHistory
from robocar_sim_tools.sensors import disturb_ranges, OdomError
from robocar_sim_tools.settings import Profile


def test_scan_noise_level_and_invalid_points_kept():
    rng = np.random.default_rng(1)
    ranges = [1.0] * 5000 + [float('inf')] * 100
    out = disturb_ranges(ranges, rng, 0.02, 0.0)
    assert np.isinf(out[5000:]).all()
    assert abs(out[:5000].mean() - 1.0) < 0.002 and 0.018 < out[:5000].std() < 0.022


def test_scan_dropout_share():
    out = disturb_ranges([1.0] * 10000, np.random.default_rng(1), 0.0, 0.05)
    assert 0.04 < np.isinf(out).mean() < 0.06
    assert (out[np.isfinite(out)] == 1.0).all()


def test_scan_without_noise_is_unchanged():
    ranges = [0.5, float('inf'), 2.0]
    assert disturb_ranges(ranges, np.random.default_rng(1), 0.0, 0.0).tolist() == ranges


def drive(error, speed=0.2, turn=0.0, seconds=10.0, dt=0.02):
    x = y = yaw = t = 0.0
    pose = error.update(t, x, y, yaw)
    for _ in range(int(seconds / dt)):
        x += math.cos(yaw) * speed * dt
        y += math.sin(yaw) * speed * dt
        yaw += turn * dt
        t += dt
        pose = error.update(t, x, y, yaw)
    return (x, y, yaw), pose


def test_odom_without_error_is_unchanged():
    true, pose = drive(OdomError(), turn=0.3)
    assert pose == pytest.approx(true, abs=1e-9)


def test_odom_scale_stretches_path():
    true, pose = drive(OdomError(scale=1.05))
    assert pose[0] == pytest.approx(true[0] * 1.05, rel=1e-6) and abs(pose[1]) < 1e-9


def test_odom_heading_drift_per_meter_and_per_second():
    true, pose = drive(OdomError(yaw_per_meter=0.02))
    assert pose[2] == pytest.approx(0.02 * 2.0, rel=1e-3)
    assert pose[1] > 0.02
    true, pose = drive(OdomError(yaw_drift=0.01), speed=0.0)
    assert pose[2] == pytest.approx(0.1, rel=1e-3)
    assert OdomError(yaw_drift=0.01, yaw_per_meter=0.02).rate(0.5) == pytest.approx(0.02)


def test_odom_keeps_real_turns():
    true, pose = drive(OdomError(scale=0.95), turn=0.5, seconds=4.0)
    assert pose[2] == pytest.approx(true[2], abs=1e-6)


def test_pose_history_returns_nearest_pose():
    history = PoseHistory()
    for i in range(10):
        history.add(i * 0.1, (float(i),))
    assert history.at(0.52) == (5.0,)
    assert history.at(0.58) == (6.0,)
    assert history.at(5.0) is None
    # Время пошло назад, и история сбрасывается.
    history.add(0.05, (42.0,))
    assert history.at(0.05) == (42.0,) and history.at(0.9) is None


def test_profile_validation():
    Profile().validate()
    for bad in ({'brightness': 0.0}, {'white_balance': (1.0, 1.0)}, {'scan_dropout': 1.5},
                {'odom_scale': 2.0}, {'pose_source': 'gps'}, {'palette_white': (200.0, 0, 0)},
                {'delay_camera': -0.1}, {'glare_strength': float('nan')}):
        with pytest.raises(ValueError):
            Profile(**bad).validate()
