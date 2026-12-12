"""LIFE45: long-range compass positive control, not a learned controller."""
import argparse
import json
import math
import random
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from neuroevolution import bai_life41_authority as life41

sim = life41.sim
SEEDS = tuple(range(42550, 42558))
ARMS = ("native", "rotated", "compass")


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def run(seed, seconds, arm):
    root_agent = sim.Agent

    class Search(root_agent):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            ident = int(self.individual.individual_id.split("-")[-1])
            self.offset = random.Random((seed + 1) * 84061 + ident * 193).choice(
                (-math.pi / 2, math.pi / 2))
            self.compass_requested = False

        def decide(self, food, snapshot, t, mode):
            super().decide(food, snapshot, t, mode)
            self.compass_requested = False
            b = self.w.body
            if b.energy > 50 or b.prev_collision or self.remaining or not food:
                return
            target = min(set(food), key=lambda p: ((p[0]-b.x)**2 + (p[1]-b.y)**2, p))
            gap = math.dist((b.x, b.y), target)
            if not 1.2 < gap <= 4.0:
                return
            self.audit["search_eligible"] += 1
            if arm == "native":
                return
            bearing = math.atan2(target[1] - b.y, target[0] - b.x)
            error = wrap(bearing - b.heading)
            # Same correction magnitude in both arms. Yoke the sham sign to a
            # fixed rotated bearing, rather than independently jittering it.
            guide = error if arm == "compass" else wrap(bearing + self.offset - b.heading)
            correction = math.copysign(min(.85, abs(error) / .7), guide)
            speed, turn = self.baseline
            requested = max(-1., min(1., turn + correction))
            self.compass_requested = abs(requested - turn) > 1e-12
            self.baseline = (speed, requested)
            # Reuse LIFE41's collision/wall fallback, not its near-food policy.
            self.cognitive = self.compass_requested

        def move_at(self, t, **kwargs):
            eligible = self.compass_requested and not self.w.body.prev_collision and not self.last_wall
            result = super().move_at(t, **kwargs)
            if eligible and not self.active:
                self.audit["search_applied"] += 1
            return result

    with patch.object(sim, "Agent", Search):
        row, schedule = life41.one(seed, seconds, "native_pause", 12)
    row["arm"] = arm
    for key in ("search_eligible", "search_applied", "wall_collisions"):
        row[key] = sum(d[key] if key in d else d["audit"].get(key, 0) for d in row["details"])
    return row, schedule


def compare(worlds):
    exposed = [w for w in worlds if min(r["search_applied"] for r in w["rows"][1:]) >= 80]
    pairs = []
    for world in exposed:
        base, sham, oracle = world["rows"]
        pairs.append(dict(
            seed=world["seed"],
            advantage=[oracle["efficiency"]/a["efficiency"]-1 if a["efficiency"] else None
                       for a in (base, sham)],
            safety=dict(survivors=oracle["alive"] >= base["alive"],
                        energy_cost=oracle["cost"] <= base["cost"]*1.05,
                        contacts=oracle["contacts"] <= base["contacts"]*1.10,
                        walls=oracle["wall_collisions"] <= base["wall_collisions"]*1.10)))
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
    worlds = []
    for seed in (42549,) if args.smoke else SEEDS:
        cases = [run(seed, 180 if args.smoke else 240, arm) for arm in ARMS]
        rows = [r for r, _ in cases]
        assert all(s == cases[0][1] for _, s in cases)
        assert all([d["initial"] for d in r["details"]] ==
                   [d["initial"] for d in rows[0]["details"]] for r in rows)
        ref, ref_schedule = life41.one(seed, 180 if args.smoke else 240, "native_pause", 12)
        assert ref_schedule == cases[0][1]
        assert all(rows[0][k] == ref[k] for k in ("records","meals","gain","cost","contacts","alive"))
        assert rows[0]["search_applied"] == 0
        if args.smoke:
            assert all(r["search_applied"] > 0 for r in rows[1:])
        worlds.append(dict(seed=seed, rows=rows))
    outcome = compare(worlds)
    compact = [{k: v for k, v in r.items() if k not in ("records", "details")}
               for w in worlds for r in w["rows"]]
    print("BAI_LIFE45_" + ("SMOKE" if args.smoke else "SUMMARY") + " " +
          json.dumps(dict(outcome=outcome, per_world=compact), allow_nan=False), flush=True)
    args.out.write_text(json.dumps(dict(outcome=outcome, worlds=worlds), allow_nan=False))
