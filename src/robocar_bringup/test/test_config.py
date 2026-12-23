"""Проверка, что каждый параметр из yaml есть в коде. Опечатку в имени ROS не заметит."""

from dataclasses import fields
from pathlib import Path

import pytest
from robocar_control.guard import GuardConfig
from robocar_control.pid import PidConfig
from robocar_control.search import SearchConfig
from robocar_control.speed import SpeedConfig
from robocar_mission.mission import MissionConfig
from robocar_mission.registry import STATIONS
from robocar_perception.brake_zone import BrakeConfig
from robocar_perception.lane import DetectorConfig
from robocar_perception.light import LightConfig
import yaml

ROOT = Path(__file__).resolve().parents[3]
FILES = sorted((ROOT / 'src/robocar_bringup/config').glob('*.yaml')) \
    + sorted((ROOT / 'tools/robot').glob('*.yaml'))
# Эти параметры объявлены в самих узлах, а не в dataclass.
NODE = {
    'mission': {'start_state', 'stations', 'station_min_path', 'station_gap',
                'station_give_up', 'laser_x', 'laser_yaw'},
    'lane_controller': {'image_timeout', 'wall_timeout'},
}


def names(cls, prefix=''):
    return {prefix + f.name for f in fields(cls)}


def known(node):
    if node == 'mission':
        groups = {'light': LightConfig, 'brake': BrakeConfig}
        groups.update({name.lower(): cls.Config for name, cls in STATIONS.items()})
        return NODE[node].union(names(MissionConfig),
                                *(names(cls, k + '.') for k, cls in groups.items()))
    return NODE[node].union(*(names(cls) for cls in (
        DetectorConfig, PidConfig, SpeedConfig, GuardConfig, SearchConfig)))


def flatten(tree, prefix=''):
    for key, value in tree.items():
        if isinstance(value, dict):
            yield from flatten(value, prefix + key + '.')
        else:
            yield prefix + key


@pytest.mark.parametrize('path', FILES, ids=lambda p: p.name)
def test_parameters_exist(path):
    data = yaml.safe_load(path.read_text(encoding='utf-8'))
    for node in NODE:
        params = data.get(node, {}).get('ros__parameters', {})
        assert set(flatten(params)) - known(node) == set()
