"""LIFE46: visit recency vs sham direction, a conventional memory baseline."""
import argparse
import json
import math
import random
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from neuroevolution import bai_life41_authority as life41

sim = life41.sim
SEEDS = tuple(range(42560, 42568))
ARMS = ("native", "sham", "visit_memory")


def tile(x, y):
    return math.floor(x / .6), math.floor(y / .6)


def advice(x, y, heading, t, recent, blocked):
    scores = []
    for side in (-1, 1):
        angle = heading + side*.65
        points = [(x+d*math.cos(angle), y+d*math.sin(angle)) for d in (.3, .6, .9, 1.2)]
        if any(blocked(*p) for p in points):
            return 0, "wall"
        cells = {tile(*p) for p in points[1::2]}
        cells.discard(tile(x,y))
        # Treat both arms the same if one side has no projected new cell.
        if not cells:
            return 0, "no_projected_cell"
        scores.append(mean(max(0., 24. - (t-recent.get(cell, -1e20))) for cell in sorted(cells)))
    if abs(scores[0] - scores[1]) < 2:
        return 0, "no_recency_contrast"
    return (1 if scores[0] > scores[1] else -1), "choice"


def choose(*args):
    return advice(*args)[0]


def self_test():
    x,y=6.3,6.3
    clear=lambda x,y:False
    left={tile(x+1.2*math.cos(.65), y-1.2*math.sin(.65)): 10.}
    assert choose(x,y,0.,10.,{},clear)==0
    assert choose(x,y,0.,11.,left,clear)==1
    assert choose(x,y,0.,38.,left,clear)==0
    assert choose(x,y,0.,11.,left,lambda x,y:y>6.5)==0


def run(seed, seconds, arm):
    root_agent = sim.Agent

    class Search(root_agent):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            ident = int(self.individual.individual_id.split("-")[-1])
            self.sham_rng = random.Random((seed + 1) * 84061 + ident * 193)
            self.recent = {}
            self.explore_requested = False
            self.previous_meals = 0
            self.fed_at = 0.

        def decide(self, food, snapshot, t, mode):
            super().decide(food, snapshot, t, mode)
            self.explore_requested = False
            b = self.w.body
            if self.meals != self.previous_meals:
                self.previous_meals = self.meals
                self.fed_at = t
            current = tile(b.x, b.y)
            self.recent.pop(current, None)
            self.recent[current] = t
            if len(self.recent) > 256:
                self.recent.pop(next(iter(self.recent)))
            if b.energy > 65 or t-self.fed_at < 5 or b.prev_collision or self.remaining:
                return
            if any((p[0]-b.x)**2 + (p[1]-b.y)**2 <= 1.2**2 for p in food):
                return
            self.audit["search_no_food"] += 1
            sign, reason = advice(b.x, b.y, b.heading, t, self.recent, self.w.blocked)
            self.audit["search_reason_"+reason] += 1
            if not sign:
                return
            self.audit["search_eligible"] += 1
            if arm == "native":
                return
            speed, turn = self.baseline
            if arm == "sham":
                sign = self.sham_rng.choice((-1, 1))
            requested = max(-1., min(1., turn + .45 * sign))
            self.explore_requested = abs(requested - turn) > 1e-12
            self.baseline = (speed, requested)
            self.cognitive = self.explore_requested

        def move_at(self, t, **kwargs):
            eligible = self.explore_requested and not self.w.body.prev_collision and not self.last_wall
            result = super().move_at(t, **kwargs)
            if eligible and not self.active:
                self.audit["search_applied"] += 1
            return result

    with patch.object(sim, "Agent", Search):
        row, schedule = life41.one(seed, seconds, "native_pause", 12)
    row["arm"] = arm
    for key in ("search_no_food", "search_eligible", "search_applied", "wall_collisions",
                "search_reason_wall", "search_reason_no_projected_cell",
                "search_reason_no_recency_contrast"):
        row[key] = sum(d[key] if key in d else d["audit"].get(key, 0) for d in row["details"])
    return row, schedule


def compare(worlds):
    exposed = [w for w in worlds if min(r["search_applied"] for r in w["rows"][1:]) >= 80]
    pairs = []
    for world in exposed:
        base, sham, memory = world["rows"]
        pairs.append(dict(
            seed=world["seed"],
            advantage=[memory["efficiency"]/a["efficiency"]-1 if a["efficiency"] else None
                       for a in (base, sham)],
            coverage_delta=memory["visited_per_founder"] - sham["visited_per_founder"],
            safety=dict(survivors=memory["alive"] >= base["alive"],
                        energy_cost=memory["cost"] <= base["cost"]*1.05,
                        contacts=memory["contacts"] <= base["contacts"]*1.10,
                        walls=memory["wall_collisions"] <= base["wall_collisions"]*1.10)))
    gains = [p["advantage"] for p in pairs]
    means = [mean(g[i] for g in gains) if gains and all(g[i] is not None for g in gains)
             else None for i in range(2)]
    wins = sum(all(g is not None and g > 0 for g in p["advantage"]) for p in pairs)
    safety = all(all(p["safety"].values()) for p in pairs)
    passed = (len(pairs) >= 6 and all(g is not None and g >= .05 for g in means)
              and wins >= 6 and safety)
    return dict(pairs=pairs, exposed=len(pairs), mean_efficiency_gain=means,
                wins_against_both=wins, safety_all_exposed=safety, diagnostic_pass=passed)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    self_test()
    worlds = []
    for seed in (42559,) if args.smoke else SEEDS:
        cases = [run(seed, 150 if args.smoke else 240, arm) for arm in ARMS]
        rows = [r for r, _ in cases]
        assert all(s == cases[0][1] for _, s in cases)
        assert all([d["initial"] for d in r["details"]] ==
                   [d["initial"] for d in rows[0]["details"]] for r in rows)
        ref, ref_schedule = life41.one(seed, 150 if args.smoke else 240, "native_pause", 12)
        assert ref_schedule == cases[0][1]
        assert all(rows[0][k] == ref[k] for k in ("records","meals","gain","cost","contacts","alive"))
        assert rows[0]["search_applied"] == 0
        worlds.append(dict(seed=seed, rows=rows))
    outcome = compare(worlds)
    compact = [{k: v for k, v in r.items() if k not in ("records", "details")}
               for w in worlds for r in w["rows"]]
    print("BAI_LIFE46_" + ("SMOKE" if args.smoke else "SUMMARY") + " " +
          json.dumps(dict(outcome=outcome, per_world=compact), allow_nan=False), flush=True)
    args.out.write_text(json.dumps(dict(outcome=outcome, worlds=worlds), allow_nan=False))
