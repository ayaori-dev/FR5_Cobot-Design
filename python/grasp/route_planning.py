"""Reuse Cartesian solutions only during one stationary pre-pick search."""
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from math import dist
from time import monotonic


def remaining_branches(target, rows, batch):
    limits = {'H': 5, 'N': 12, 'F': 5}
    if target != sum(limits.values()):
        return list(limits)
    codes = {r['id']: r['code'] for r in batch}
    codes.update({r['id']: r['code'] for r in rows})
    counts = Counter(code[:1] for code in codes.values() if code)
    if any(counts[k] > limit for k, limit in limits.items()):
        raise ValueError('공급 라벨 수량 초과 | 적재 기록 확인 필요')
    return [k for k, limit in limits.items() if counts[k] < limit]


def diverse(plans):
    """Prioritize five distinct sites before trying nearby refinements."""
    sites, deferred = [], []
    plans = iter(plans)
    for plan in plans:
        if any(abs(plan['z']-p['z']) < 1 and dist(plan['center'], p['center']) < 10 for p in sites):
            deferred.append(plan)
        else:
            sites.append(plan)
            yield plan
            if len(sites) == 5:
                break
    yield from deferred
    yield from plans


class PartialPathError(ValueError):
    """MoveIt returned a valid response but only solved part of the path."""


class RouteSearch:
    def __init__(self, stop=None):
        self.stop = stop
        self.cache = {}
        self.stats = Counter()

    @contextmanager
    def measure(self, kind, zone):
        start = monotonic()
        before = self.stats.copy()
        try:
            yield
        finally:
            delta = self.stats - before
            print(f'{kind} → {zone} | 계획 {monotonic()-start:.2f}초 | '
                  f'구간 계산 {delta["calls"]}회, 실패 {delta["errors"]}회 | '
                  f'성공 재사용 {delta["hits"]}회, 실패 중복 생략 {delta["skips"]}회', flush=True)

    def leg(self, fn, planner, joints, goal, angle, distance, *, transit, fine=False):
        if self.stop is not None and self.stop.is_set():
            raise ValueError('중단 요청')
        key = (id(planner), tuple(joints), tuple(goal.flat), angle, distance, transit, fine)
        if key in self.cache:
            value = self.cache[key]
            if isinstance(value, str):
                self.stats['skips'] += 1
                raise PartialPathError(value)
            self.stats['hits'] += 1
            return deepcopy(value)
        self.stats['calls'] += 1
        try:
            result = fn(planner, planner.cart, planner.fk, joints, goal, angle, distance, transit=transit, fine=fine)
        except ValueError as exc:
            self.stats['errors'] += 1
            if isinstance(exc, PartialPathError):
                self.cache[key] = str(exc)
            raise
        self.cache[key] = deepcopy(result)
        return result
