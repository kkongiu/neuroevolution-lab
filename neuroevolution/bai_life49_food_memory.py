"""LIFE49: does a fly's own last meal predict future food outside sensory range?"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from neuroevolution import bai_life41_authority as life41

sim = life41.sim
SEEDS = tuple(range(42600, 42608))
PERIOD = 4 * sim.DT
HORIZON = round(12 / PERIOD)
SAMPLE = round(2 / PERIOD)
RADIUS = .75


def targets(x, y, meal, blocked):
    dx, dy = meal[0] - x, meal[1] - y
    points = (meal, (x-dy, y+dx), (x+dy, y-dx))
    # Straight corridors to all three points: the geometry screen is shared.
    for qx, qy in points:
        if any(blocked(x+(qx-x)*k/12, y+(qy-y)*k/12) for k in range(1, 13)):
            return None
    return points


def occupied(food, points):
    return tuple(any((px-x)**2 + (py-y)**2 <= RADIUS**2 for px, py in food)
                 for x, y in points)


def per_seed(seed, seconds):
    parent = sim.Agent
    native_feed = sim.feed
    food_at, last_meal = {}, {}
    samples, counts = [], Counter()

    def feed(agents, food, t):
        previous = [a.meals for a in agents]
        n = native_feed(agents, food, t)
        for a, before in zip(agents, previous):
            if a.meals > before:
                b = a.w.body
                last_meal[a.individual.individual_id] = (t, (b.x, b.y))
        return n

    class Measured(parent):
        def decide(self, food, snapshot, t, mode):
            super().decide(food, snapshot, t, mode)
            tick = round(t / PERIOD)
            if tick > round(seconds / PERIOD):
                raise AssertionError("decision outside world")
            if tick not in food_at:
                food_at[tick] = tuple(food)
            if tick % SAMPLE or (tick+HORIZON)*PERIOD >= seconds:
                return
            b = self.w.body
            if b.energy > 65 or b.prev_collision or self.remaining:
                return
            if any((x-b.x)**2 + (y-b.y)**2 <= 1.2**2 for x, y in food):
                return
            counts["hungry_outside_sensory"] += 1
            previous = last_meal.get(self.individual.individual_id)
            if previous is None or not 4 <= t-previous[0] <= 45:
                return
            counts["meal_age_ok"] += 1
            meal = previous[1]
            if not 1.2 < math.dist((b.x, b.y), meal) <= 5.0:
                return
            counts["meal_distance_ok"] += 1
            points = targets(b.x, b.y, meal, self.w.blocked)
            if points is None:
                return
            counts["geometry_ok"] += 1
            if any(occupied(food, points)):
                return  # same zero occupancy at query across all three targets
            counts["empty_at_query"] += 1
            samples.append((tick+HORIZON, points))

    with patch.object(sim, "Agent", Measured), patch.object(sim, "feed", feed):
        row, schedule = life41.one(seed, seconds, "native_pause", 12)
    ref, ref_schedule = life41.one(seed, seconds, "native_pause", 12)
    assert schedule == ref_schedule
    assert all(row[k] == ref[k] for k in ("records", "initial", "meals", "cost", "gain",
                                         "contacts", "alive", "supplied", "distance",
                                         "wall_collisions", "zero_steps"))
    return outcome(seed, counts, samples, food_at, row)


def outcome(seed, counts, samples, food_at, row):
    outcomes = [occupied(food_at[t], p) for t, p in samples if t in food_at]
    n = len(outcomes)
    hits = [sum(o[k] for o in outcomes) for k in range(3)]
    advantage = (hits[0] - (hits[1]+hits[2])/2)/n if n else None
    return dict(seed=seed, funnel=dict(counts), paired=n,
                missing_at_label=len(samples)-n, hits=hits,
                advantage=advantage, native_meals=row["meals"], native_alive=row["alive"])


def aggregate(rows):
    eligible = [r for r in rows if r["paired"] >= 20]
    effect = mean(r["advantage"] for r in eligible) if eligible else None
    wins = sum(r["advantage"] > 0 for r in eligible)
    return dict(adequate_worlds=len(eligible), mean_paired_advantage=effect,
                positive_worlds=wins, support=len(eligible)>=6 and effect>=.05 and wins>=6,
                per_world=rows)


def self_test():
    assert targets(0,0,(3,0),lambda x,y:False) == ((3,0),(0,3),(0,-3))
    assert targets(0,0,(3,0),lambda x,y:y>2) is None
    assert occupied(((3.7,0),(0,4)),((3,0),(0,3),(0,-3))) == (True,False,False)
    r = outcome(1, {}, [(2, ((3,0),(0,3),(0,-3))), (3, ((3,0),(0,3),(0,-3)))],
                {2: ((3,0),(0,-3))}, dict(meals=1,alive=1))
    assert (r["paired"],r["missing_at_label"],r["hits"],r["advantage"]) == (1,1,[1,0,1],.5)
    assert not aggregate([{"paired":19, "advantage":.9}]*8)["support"]
    assert aggregate([{"paired":20, "advantage":.06}]*6)["support"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--fixtures", action="store_true")
    args = p.parse_args()
    self_test()
    if not args.fixtures:
        if not args.out:
            p.error("--out required")
        result = aggregate([per_seed(s, 100 if args.smoke else 240)
                            for s in ((42599,) if args.smoke else SEEDS)])
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
        print(("BAI_LIFE49_SMOKE " if args.smoke else "BAI_LIFE49_SUMMARY ")
              +json.dumps(result, allow_nan=False), flush=True)
