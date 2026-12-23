"""Поиск потерянной полосы: робот поворачивается на месте туда и обратно."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class SearchConfig:
    # Скорость поворота, рад/с. 0 — не искать, а стоять, пока полоса не появится.
    search_rate: float = 0.0
    # Сколько секунд подождать до поиска: вдруг мешал блик, и он уйдёт сам.
    search_after: float = 1.0
    # На сколько поворачивать в каждую сторону от курса, на котором потеряли полосу, рад.
    search_angle: float = 0.6
    # Сколько раз посмотреть в обе стороны, прежде чем сдаться и стоять.
    search_rounds: int = 2
    # Если на кадре разница между светлым и тёмным меньше этой, объектив закрыт, и искать
    # нечего: робот просто стоит. На трассе она больше 100, под ладонью около 30.
    search_min_contrast: float = 60.0

    def validate(self):
        values = (self.search_rate, self.search_after, self.search_angle)
        if not all(math.isfinite(v) and v >= 0 for v in values):
            raise ValueError('search parameters must be finite and nonnegative')
        if self.search_rate > 1.0 or not 0.1 <= self.search_angle <= 1.2 \
                or not 1 <= self.search_rounds <= 10 \
                or not 0 <= self.search_min_contrast <= 255:
            raise ValueError('search parameters out of range')


class Search:
    """Решает, куда поворачивать: сначала туда, где полосу видели в последний раз."""

    # Сколько секунд надо видеть полосу, чтобы считать её найденной.
    FOUND = 1.0

    def __init__(self, config):
        self.config = config
        self.side = 1.0
        self.reset()

    def reset(self):
        self.since = None
        self.seen = None
        self.stamp = None
        self.turned = 0.0
        self.heading = None
        self.goals = None

    def found(self, angle, stamp):
        """Полоса видна; angle — направление на неё, рад (вправо плюс)."""
        if abs(angle) > 0.05:
            self.side = -math.copysign(1.0, angle)
        if self.seen is None:
            self.seen = stamp
        elif stamp - self.seen >= self.FOUND:
            self.reset()
            self.seen = stamp

    def step(self, stamp, heading=None):
        """Скорость поворота для поиска, рад/с; heading — курс по одометрии или None."""
        cfg = self.config
        self.seen = None
        if cfg.search_rate <= 0:
            return 0.0
        if self.since is None:
            self.since = stamp
        if stamp - self.since < cfg.search_after:
            self.stamp = None
            self.heading = heading
            return 0.0
        if self.goals is None:
            self.goals = [self.side * cfg.search_angle, -self.side * cfg.search_angle] \
                * cfg.search_rounds + [0.0]
            self.rate = 0.0
        # Сколько уже повернулись: по одометрии, а без неё — по своей же прошлой команде.
        if heading is not None and self.heading is not None:
            self.turned += math.remainder(heading - self.heading, math.tau)
        elif self.stamp is not None:
            self.turned += self.rate * min(0.5, stamp - self.stamp)
        self.heading, self.stamp = heading, stamp
        while self.goals and abs(self.goals[0] - self.turned) < 0.05:
            self.goals.pop(0)
        self.rate = math.copysign(cfg.search_rate, self.goals[0] - self.turned) \
            if self.goals else 0.0
        return self.rate
