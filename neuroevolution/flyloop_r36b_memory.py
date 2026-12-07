"""Opt-in short spatial memory for fly-only foraging; no default rule changes."""
import argparse
import json
import math
import random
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

    def __init__(self):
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
        if energy >= HUNGER or now - self.last_meal < DRY_S or near_food or collision:
            return 0.0

        def recent(angle):
            angle += heading
            k = cell(x + LOOK * math.cos(angle), y + LOOK * math.sin(angle))
            timestamp = self.seen.get(k)
            return 0.0 if timestamp is None else 1.0 - (now - timestamp) / TTL_S

        ahead, left, right = recent(0.0), recent(FAN), recent(-FAN)
        if left < min(ahead, right):
            return TURN_BIAS
        if right < min(ahead, left):
            return -TURN_BIAS
        return 0.0


class RememberingFly(sim.Agent):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.search_memory = SearchMemory()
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
            self.baseline = speed, max(-1.0, min(1.0, turn + bias))
            self.memory_turns += 1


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


def compare(seed=42401, seconds=240):
    baseline_plan = sim.enc.fields.plan
    original_agent = sim.Agent
    rows = {}
    schedules = {}
    for arm in ("control", "memory"):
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
             patch.object(sim.m, "choices", return_value=()), \
             patch.object(sim, "Agent", RememberingFly if arm == "memory" else original_agent):
            row = sim.episode(seed, 48301, 2, "off", horizon=seconds, physical_seconds=True,
                              predators=0, prey_count=12, rare=False, food_multiplier=5,
                              food_layout="clustered", hunt_observer=observe)
        assert not row["births"] and len(row["records"]) == 12
        assert all(k == "prey" for k in row["species"].values())
        rows[arm] = dict(seconds=row["seconds"], reason=row["reason"], alive=row["alive"],
                         meals=row["meals"], gain=row["gain"], cost=row["cost"],
                         meals_per_energy=row["meals"] / row["cost"],
                         memory_turns=sum(getattr(a, "memory_turns", 0) for a in agents.values()))
        schedules[arm] = schedule
        print("R36B_ARM " + json.dumps({arm: rows[arm]}, sort_keys=True), flush=True)
    assert schedules["control"] == schedules["memory"]
    a, b = rows["control"], rows["memory"]
    promising = (b["memory_turns"] > 0 and b["meals"] > a["meals"]
                 and b["meals_per_energy"] > a["meals_per_energy"]
                 and b["cost"] <= a["cost"] * 1.05 and b["alive"] >= a["alive"])
    print("R36B_RESULT " + json.dumps(dict(seed=seed, horizon_seconds=seconds,
          promising_on_this_seed=promising, arms=rows), sort_keys=True), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    self_test()
    if not args.self_test:
        compare()
