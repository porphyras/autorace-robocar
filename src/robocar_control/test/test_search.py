import math

import pytest
from robocar_control.search import Search, SearchConfig

ON = SearchConfig(search_rate=0.3)
DT = 0.066


def drive(search, seconds, start=10.0, follow=True):
    """Прогнать кадры без полосы и вернуть список (время, команда, курс)."""
    heading, log, rate = 1.0, [], 0.0
    for i in range(int(seconds / DT)):
        stamp = start + i * DT
        heading = math.remainder(heading + rate * DT, math.tau)
        rate = search.step(stamp, heading if follow else None)
        log.append((stamp, rate, math.remainder(heading - 1.0, math.tau)))
    return log


def test_off_by_default():
    assert all(rate == 0.0 for _, rate, _ in drive(Search(SearchConfig()), 5.0))


@pytest.mark.parametrize('follow', [True, False])
def test_waits_then_sweeps_both_sides_and_gives_up(follow):
    search = Search(ON)
    # Полосу видели справа, поэтому сначала поворот вправо.
    search.found(0.4, 9.0)
    log = drive(search, 60.0, follow=follow)
    assert all(rate == 0.0 for stamp, rate, _ in log if stamp < 10.9)
    first = next(rate for _, rate, _ in log if rate)
    assert first == -0.3
    turned = [heading for _, _, heading in log]
    assert min(turned) == pytest.approx(-0.6, abs=0.08)
    assert max(turned) == pytest.approx(0.6, abs=0.08)
    # В конце робот стоит на том же курсе, с которого начал.
    assert log[-1][1] == 0.0 and abs(log[-1][2]) < 0.08


def test_short_flash_of_lane_does_not_restart_search():
    search = Search(ON)
    drive(search, 2.0)
    goals = list(search.goals)
    search.found(0.1, 12.1)
    assert search.step(12.2, 1.0) != 0.0 and len(search.goals) <= len(goals)
    # Полосу видно дольше секунды, поиск закончен.
    search.found(0.1, 13.0)
    search.found(0.1, 14.1)
    assert search.goals is None and search.step(14.2, 1.0) == 0.0


def test_config_validation():
    ON.validate()
    with pytest.raises(ValueError):
        SearchConfig(search_rate=2.0).validate()
    with pytest.raises(ValueError):
        SearchConfig(search_angle=0.0).validate()
