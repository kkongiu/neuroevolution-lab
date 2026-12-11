"""LIFE42: same-state motor replay; diagnostic only, never controls live flies."""
import argparse
from copy import copy, deepcopy
import json
import math
from pathlib import Path
from unittest.mock import patch

from neuroevolution import bai_life41_authority as life41

sim = life41.sim
SEEDS = tuple(range(42520, 42528))
CASES = ("native", "toward", "away")


def angle(x):
    return math.atan2(math.sin(x), math.cos(x))


def step_replay(agent, target, t, sign, native_move):
    clone = copy(agent)
    clone.w = copy(agent.w)
    clone.w.body = deepcopy(agent.w.body)
    clone.reflex = deepcopy(agent.reflex)
    speed, turn = agent.baseline
    clone.baseline = speed, max(-1., min(1., turn + .3 * sign))
    target_bearing = math.atan2(target[1] - clone.w.body.y, target[0] - clone.w.body.x)
    first, min_gap, walls = None, float("inf"), 0
    for i in range(4):
        st = native_move(clone, t + i * sim.DT)
        b = clone.w.body
        walls += int(bool(st["collision"]))
        gap = math.dist((b.x, b.y), target)
        min_gap = min(gap, min_gap)
        if i == 0:
            first = (b.x, b.y, b.heading, gap, abs(angle(target_bearing - b.heading)))
        # Retain physical/reflex update without changing shared food or peers.
        if clone.reflex:
            clone.reflex.observe(b.speed, b.heading, b.turn, sim.DT, bool(st["collision"]))
    return first, min_gap, walls


def replay(seed, seconds):
    native = sim.Agent
    rows = []

    class Instrumented(native):
        def decide(self, food, snapshot, t, mode):
            super().decide(food, snapshot, t, mode)
            self.probe = None
            b = self.w.body
            if b.energy >= 90. or b.prev_collision or self.remaining or not food:
                return
            target = min(food, key=lambda p: (math.dist((b.x, b.y), p), p[0], p[1]))
            gap = math.dist((b.x, b.y), target)
            if not .55 < gap <= 1.2:
                return
            error = angle(math.atan2(target[1]-b.y, target[0]-b.x)-b.heading)
            if abs(error) >= .10:
                self.probe = target, gap, error, t

        def move_at(self, t, **kwargs):
            probe = getattr(self, "probe", None)
            self.probe = None
            if not probe or probe[-1] != t or self.active or self.last_wall:
                return super().move_at(t, **kwargs)
            target, gap, error, _ = probe
            sign = 1 if error > 0 else -1
            cases = [step_replay(self, target, t, d, native.move_at) for d in (0, sign, -sign)]
            st = super().move_at(t, **kwargs)
            b = self.w.body
            assert max(abs(x-y) for x,y in zip(cases[0][0][:3], (b.x,b.y,b.heading))) < 1e-10
            rows.append(dict(t=t, id=self.individual.individual_id, distance=gap, angular_error=error,
                             cases={arm:dict(gap_1=v[0][3], error_1=v[0][4], min_gap_4=v[1], walls_4=v[2])
                                    for arm,v in zip(CASES,cases)}))
            return st

    with patch.object(sim, "Agent", Instrumented):
        baseline, _ = life41.one(seed, seconds, "native_pause", 12)
    assert rows and baseline["changed"] == 0
    return dict(seed=seed, seconds=seconds, rows=rows)


def metrics(rows):
    n=len(rows)
    def rate(test):
        return sum(test(r["cases"]) for r in rows)/n
    return dict(n=n, mechanical_contrast=rate(lambda c: abs(c["toward"]["error_1"]-c["away"]["error_1"])>=.005),
                closer_heading=rate(lambda c: c["native"]["error_1"]-c["toward"]["error_1"]>=.005),
                native_reach_1=rate(lambda c: c["native"]["gap_1"]<=.55),
                toward_reach_1=rate(lambda c: c["toward"]["gap_1"]<=.55),
                native_reach_4=rate(lambda c: c["native"]["min_gap_4"]<=.55),
                toward_reach_4=rate(lambda c: c["toward"]["min_gap_4"]<=.55),
                away_reach_4=rate(lambda c: c["away"]["min_gap_4"]<=.55),
                added_reach_4=rate(lambda c: c["toward"]["min_gap_4"]<=.55<c["native"]["min_gap_4"]))


def aggregate(root):
    worlds=[replay(seed,60) for seed in SEEDS]
    per_seed=[dict(seed=w["seed"],**metrics(w["rows"])) for w in worlds]
    keys=list(per_seed[0])[2:]
    mean={k: sum(w[k] for w in per_seed)/len(per_seed) for k in keys}
    strata={}
    for lo,hi in ((.55,.70),(.70,.90),(.90,1.20)):
        subset=[r for w in worlds for r in w["rows"] if lo<r["distance"]<=hi]
        if subset:
            strata[f"{lo:.2f}–{hi:.2f}"]=metrics(subset)
    print("BAI_LIFE42_SUMMARY "+json.dumps(dict(mean=mean,per_seed=per_seed,strata_pooled=strata)),flush=True)
    root.write_text(json.dumps(dict(mean=mean,per_seed=per_seed,strata_pooled=strata,worlds=worlds),indent=2,allow_nan=False))


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    if args.smoke:
        data=replay(42519,20)
        print("BAI_LIFE42_SMOKE",len(data["rows"]))
        args.out.write_text(json.dumps(data))
    else:
        aggregate(args.out)
