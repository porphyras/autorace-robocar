"""Чтение параметров робота из yaml, чтобы запускать его детекторы без ROS."""

from dataclasses import fields
import os
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _name in ('perception', 'lidar', 'control', 'mission'):
    sys.path.insert(0, os.path.join(ROOT, 'src', 'robocar_' + _name))
from robocar_mission.finish import FinishConfig  # noqa: E402, I100
from robocar_mission.gate import GateConfig  # noqa: E402
from robocar_mission.parking import ParkingConfig  # noqa: E402
from robocar_perception.brake_zone import BrakeConfig  # noqa: E402
from robocar_perception.lane import DetectorConfig  # noqa: E402
from robocar_perception.light import LightConfig  # noqa: E402

DEFAULT_CONFIG = os.path.join(ROOT, 'src', 'robocar_bringup', 'config', 'robocar.yaml')
# Какой класс настроек у каждой группы параметров узла mission.
MISSION_GROUPS = {'light': LightConfig, 'parking': ParkingConfig, 'gate': GateConfig,
                  'finish': FinishConfig, 'brake': BrakeConfig}


def flatten(tree, prefix=''):
    """Превратить {'a': {'b': 1}} в {'a.b': 1}, как это делает ROS."""
    flat = {}
    for key, value in tree.items():
        name = f'{prefix}{key}'
        if isinstance(value, dict):
            flat.update(flatten(value, name + '.'))
        else:
            flat[name] = value
    return flat


def load_params(paths):
    """Прочитать файлы по порядку, поздний важнее. Вернуть {узел: {имя: значение}}."""
    params = {}
    for path in paths:
        with open(path, encoding='utf-8') as f:
            data = yaml.safe_load(f) or {}
        for node, body in data.items():
            values = (body or {}).get('ros__parameters', {})
            params.setdefault(node, {}).update(flatten(values))
    return params


def make(cls, values, prefix=''):
    """Собрать настройки класса cls из словаря. Лишние ключи пропускаются."""
    kwargs = {}
    for f in fields(cls):
        key = prefix + f.name
        if key in values:
            value = values[key]
            kwargs[f.name] = tuple(value) if isinstance(value, list) else value
    cfg = cls(**kwargs)
    cfg.validate()
    return cfg


def configs(paths=(DEFAULT_CONFIG,)):
    """Настройки всех детекторов: lane, light, parking, gate, finish, brake."""
    params = load_params(paths)
    mission = params.get('mission', {})
    out = {'lane': make(DetectorConfig, params.get('lane_controller', {}))}
    for name, cls in MISSION_GROUPS.items():
        out[name] = make(cls, mission, name + '.')
    return out
