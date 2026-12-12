"""LIFE43: trace tiny steering residuals through the existing simulated motor."""
import argparse
from contextlib import ExitStack
from copy import copy, deepcopy
import json
import math
from pathlib import Path
from statistics import median
from unittest.mock import patch

from neuroevolution import bai_life41_authority as life41
from neuroevolution import bai_life42_replay as life42

sim = life41.sim
enc = sim.enc
SEEDS = tuple(range(42532, 42538))
STAGES = ("requested", "satiety", "thermal", "capacity", "reflex", "motor")


def replay_case(agent, t, target, sign, native_move):
    clone = copy(agent)
    clone.w = copy(agent.w)
    clone.w.body = deepcopy(agent.w.body)
    clone.w.visited = set(agent.w.visited)
    clone.reflex = deepcopy(agent.reflex)
    speed, turn = agent.baseline
    clone.baseline = speed, max(-1., min(1., turn + .3 * sign))
    activity, protect, ground = enc.dna.activity, enc.aq.c.protect, enc.aq.ground_model.ground_integrate
    log, output = {}, []

    def act(*args, **kwargs):
        cmd = activity(*args, **kwargs)
        log["satiety"] = cmd[1]
        return cmd

    def thermal(*args, **kwargs):
        cmd, urgency = protect(*args, **kwargs)
        log["thermal"], log["urgency"] = cmd[1], urgency
        return cmd, urgency

    def integrate(w, cmd, *args, **kwargs):
        log["motor"] = cmd[1]
        return ground(w, cmd, *args, **kwargs)

    with ExitStack() as stack:
        stack.enter_context(patch.object(enc.dna, "activity", act))
        stack.enter_context(patch.object(enc.aq.c, "protect", thermal))
        stack.enter_context(patch.object(enc.aq.ground_model, "ground_integrate", integrate))
        if clone.reflex:
            limit = clone.reflex.command_limited

            def reflex(cmd, *args, **kwargs):
                final = limit(cmd, *args, **kwargs)
                log["capacity"], log["reflex"] = cmd[1], final[1]
                return final

            stack.enter_context(patch.object(clone.reflex, "command_limited", reflex))
        for i in range(12):
            log.clear()
            log["requested"] = clone.baseline[1]
            st = native_move(clone, t + i * sim.DT)
            b = clone.w.body
            log.setdefault("capacity", log["motor"])
            log.setdefault("reflex", log["motor"])
            log.update(x=b.x, y=b.y, heading=b.heading, angular_speed=b.turn, wall=int(bool(st["collision"])),
                       gap=math.dist((b.x, b.y), target), cost=st["metabolic_cost"])
            output.append(dict(log))
            if clone.reflex:
                clone.reflex.observe(b.speed, b.heading, b.turn, sim.DT, bool(st["collision"]))
    return output


def world(seed, seconds):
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
            error = life42.angle(math.atan2(target[1] - b.y, target[0] - b.x) - b.heading)
            if abs(error) >= .10:
                self.probe = target, gap, error, t

        def move_at(self, t, **kwargs):
            probe = getattr(self, "probe", None)
            self.probe = None
            if not probe or probe[-1] != t or self.active or self.last_wall:
                return super().move_at(t, **kwargs)
            target, gap, error, _ = probe
            sign = 1 if error > 0 else -1
            cases = [replay_case(self, t, target, d, native.move_at) for d in (0, sign, -sign)]
            before = set(self.w.visited)
            st = super().move_at(t, **kwargs)
            b = self.w.body
            n0 = cases[0][0]
            assert max(abs(n0[k]-v) for k,v in (("x", b.x), ("y", b.y), ("heading", b.heading),
                                              ("angular_speed", b.turn), ("cost", st["metabolic_cost"]))) < 1e-10
            assert self.w.visited == before | {(int(b.x), int(b.y))}
            rows.append(dict(t=t, id=self.individual.individual_id, distance=gap, error=error,
                             signs={k:v for k,v in zip(("native","toward","away"),cases)}))
            return st

    with patch.object(sim, "Agent", Instrumented):
        observed, schedule = life41.one(seed, seconds, "native_pause", 12)
    native_row, expected_schedule = life41.one(seed, seconds, "native_pause", 12)
    assert schedule == expected_schedule
    assert {k:v for k,v in observed.items() if k != "details"} == {k:v for k,v in native_row.items() if k != "details"}
    assert rows and all(all(s in r["signs"]["toward"][0] for s in STAGES) for r in rows)
    return dict(seed=seed, seconds=seconds, rows=rows)


def measures(rows):
    pairs = [(r["signs"]["toward"],r["signs"]["away"],r["signs"]["native"],1 if r["error"]>0 else -1)
             for r in rows]
    med = {s:median(abs(a[0][s]-b[0][s]) for a,b,_,_ in pairs) for s in STAGES}
    by_step={}
    for step in (1,4,12):
        i=step-1
        def reachable(trace):
            return min(t["gap"] for t in trace[:step])<=.55
        delta=[life42.angle(a[i]["heading"]-b[i]["heading"])*sign for a,b,_,sign in pairs]
        by_step[str(step)]=dict(
            heading_separation_median_rad=median(delta), aligned_fraction=sum(d>1e-8 for d in delta)/len(delta),
            native_reach=sum(reachable(n) for _,_,n,_ in pairs)/len(delta),
            toward_reach=sum(reachable(a) for a,_,_,_ in pairs)/len(delta),
            added_reach=sum(reachable(a) and not reachable(n) for a,_,n,_ in pairs)/len(delta))
    return dict(n=len(rows),median_abs_stage_separation=med,steps=by_step)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    worlds = [world(42531,20)] if args.smoke else [world(s,60) for s in SEEDS]
    results = [dict(seed=w["seed"],**measures(w["rows"])) for w in worlds]
    print("BAI_LIFE43_"+("SMOKE" if args.smoke else "SUMMARY")+" "+json.dumps(results), flush=True)
    args.out.write_text(json.dumps(dict(per_seed=results,worlds=worlds),separators=(",",":"),allow_nan=False))
