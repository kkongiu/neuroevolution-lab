"""Matched fly-only comparison: allow a side tie when forward was visited."""
import argparse
import json
import math
import random
from collections import Counter
from unittest.mock import patch

from neuroevolution import flyloop_r33b as sim

TTL_S = 12.0
CELL = 0.6
LOOK = 1.0
FAN = math.pi / 4
HUNGER = 70.0
DRY_S = 3.0
TURN_BIAS = 0.30

def cell(x, y):
    return math.floor(x / CELL), math.floor(y / CELL)

class SearchMemory:
    """Remember visited cells, not food locations or distant arena state."""

    def __init__(self, *, break_ties=False, side=1):
        self.break_ties = break_ties
        self.side = side
        self.decisions = Counter()
        self.seen = {}
        self.meals = 0
        self.last_meal = 0.0

    def choose(self, x, y, heading, energy, meals, near_food, collision, now):
        if meals != self.meals:
            self.meals = meals
            self.last_meal = now
            self.seen.clear()
        self.seen = {key: t for key, t in self.seen.items() if now - t < TTL_S}
        self.seen[cell(x, y)] = now
        if energy >= HUNGER:
            self.decisions['not_hungry'] += 1
            return 0.0
        if now - self.last_meal < DRY_S:
            self.decisions['recent_meal'] += 1
            return 0.0
        if near_food:
            self.decisions['food_near'] += 1
            return 0.0
        if collision:
            self.decisions['collision'] += 1
            return 0.0

        def recent(angle):
            angle += heading
            k = cell(x + LOOK * math.cos(angle), y + LOOK * math.sin(angle))
            timestamp = self.seen.get(k)
            return 0.0 if timestamp is None else 1.0 - (now - timestamp) / TTL_S

        ahead, left, right = recent(0.0), recent(FAN), recent(-FAN)
        if left < min(ahead, right):
            self.decisions['unique_side'] += 1
            return TURN_BIAS
        if right < min(ahead, left):
            self.decisions['unique_side'] += 1
            return -TURN_BIAS
        if left == right and left < ahead:
            key = 'side_tie_taken' if self.break_ties else 'side_tie_skipped'
            self.decisions[key] += 1
            return self.side * TURN_BIAS if self.break_ties else 0.0
        self.decisions['no_better_side'] += 1
        return 0.0


class RememberingFly(sim.Agent):
    break_ties = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Stable opposite sides across founders; does not consume any world RNG.
        side = 1 if int(self.individual.individual_id.rsplit('-', 1)[-1]) % 2 == 0 else -1
        self.search_memory = SearchMemory(break_ties=self.break_ties, side=side)
        self.memory_turns = 0

    def decide(self, food, snapshot, t, mode):
        super().decide(food, snapshot, t, mode)
        b = self.w.body
        # A local feeding-range veto, not an input about distant food positions.
        food_in_reach = any(math.dist((b.x, b.y), p) <= .55 for p in food)
        bias = self.search_memory.choose(b.x, b.y, b.heading, b.energy, self.meals,
                                         food_in_reach, b.prev_collision, t)
        if bias:
            speed, turn = self.baseline
            adjusted = max(-1.0, min(1.0, turn + bias))
            self.baseline = speed, adjusted
            self.memory_turns += adjusted != turn


class TieBreakingFly(RememberingFly):
    break_ties = True


def self_test():
    def memory():
        m = SearchMemory()
        m.seen[cell(10.0, 9.0)] = 2.0  # Straight ahead (from x=9).
        m.seen[cell(9.71, 8.29)] = 2.0  # The clockwise side.
        return m

    def choose(m, *, t=4.0, energy=50.0, meals=0, nearby=False, collision=False):
        return m.choose(9.0, 9.0, 0.0, energy, meals, nearby, collision, t)

    assert choose(memory()) == TURN_BIAS
    assert choose(memory(), nearby=True) == 0.0
    assert choose(memory(), collision=True) == 0.0
    assert choose(memory(), energy=85.0) == 0.0
    fed = memory()
    assert choose(fed, meals=1) == 0.0 and fed.last_meal == 4.0
    expired = memory()
    assert choose(expired, t=15.0) == 0.0 and len(expired.seen) == 1
    assert choose(SearchMemory()) == 0.0
    for enabled in (False, True):
        for side in (-1, 1):
            tie = SearchMemory(break_ties=enabled, side=side)
            tie.seen[cell(10.0, 9.0)] = 2.0
            assert choose(tie) == (side * TURN_BIAS if enabled else 0.0)
            assert tie.decisions['side_tie_taken' if enabled else 'side_tie_skipped'] == 1
    assert choose(SearchMemory(break_ties=True)) == 0.0


def compare(seed=42401, seconds=240):
    baseline_plan = sim.enc.fields.plan
    rows = {}
    schedules = {}
    for arm, agent_type in (("original", RememberingFly), ("tie_break", TieBreakingFly)):
        rng = random.Random((seed + 1) * 987641 + 35024)
        schedule = []
        agents = {}

        def plan(world, environment, index, horizon, count):
            for tick, _, energy in baseline_plan(world, environment, index, horizon, count):
                point = sim.random_birth_position(rng, world.blocked, (), tries=1000)
                assert point is not None
                schedule.append((tick, point, energy))
            return tuple(schedule)

        def observe(phase, t, living, species, transfers):
            for a in living:
                agents[a.individual.individual_id] = a
            return ()

        # No predators or offspring in either arm: measure only foraging.
        with patch.object(sim.enc.fields, "plan", plan), \
             patch.object(sim.m, "choices", new=lambda *args, **kwargs: ()), \
             patch.object(sim, "Agent", agent_type):
            row = sim.episode(seed, 48301, 2, "off", horizon=seconds, physical_seconds=True,
                              predators=0, prey_count=12, rare=False, food_multiplier=5,
                              food_layout="clustered", hunt_observer=observe)
        assert not row["births"] and len(row["records"]) == 12
        assert all(k == "prey" for k in row["species"].values())
        totals = Counter()
        for a in agents.values():
            totals.update(a.search_memory.decisions)
        rows[arm] = dict(decisions=dict(totals), seconds=row["seconds"], reason=row["reason"], alive=row["alive"],
                         meals=row["meals"], gain=row["gain"], cost=row["cost"],
                         meals_per_energy=row["meals"] / row["cost"],
                         memory_turns=sum(getattr(a, "memory_turns", 0) for a in agents.values()))
        schedules[arm] = schedule
        print("R36C_ARM " + json.dumps({arm: rows[arm]}, sort_keys=True), flush=True)
    assert schedules['original'] == schedules['tie_break']
    a, b = rows['original'], rows['tie_break']
    promising = (b["memory_turns"] > 0 and b["meals"] > a["meals"]
                 and b["meals_per_energy"] > a["meals_per_energy"]
                 and b["cost"] <= a["cost"] * 1.05 and b["alive"] >= a["alive"])
    print("R36C_RESULT " + json.dumps(dict(seed=seed, horizon_seconds=seconds,
          promising_on_this_seed=promising, arms=rows), sort_keys=True), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    self_test()
    if not args.self_test:
        compare()
