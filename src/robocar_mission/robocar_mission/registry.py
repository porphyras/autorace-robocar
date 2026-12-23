"""Станции трассы по именам; порядок задаёт параметр stations."""

from robocar_mission import parking
from robocar_mission.construction import Construction
from robocar_mission.finish import FinishStation
from robocar_mission.gate import GateStation

# У каждого класса станции есть Config — dataclass с её настройками.
STATIONS = {}
STATIONS[Construction.name] = Construction
STATIONS['PARKING'] = parking.Parking
STATIONS[GateStation.name] = GateStation
STATIONS[FinishStation.name] = FinishStation
