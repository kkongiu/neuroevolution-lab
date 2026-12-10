"""BAI-LIFE01: controlled F65 integration in unchanged R36D fly-only ecology."""
import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
import random
import subprocess
import time
from unittest.mock import patch

from neuroevolution import flyloop_r33b as sim

ARMS = ("native", "direct_frozen", "residual_frozen", "residual_plastic")
SEALED = tuple(range(42412, 42420))

class Bridge:
    def __enter__(self):
        worker = Path(__file__).with_name("bai_fly_worker.js")
        self.p = subprocess.Popen(["node", str(worker)], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, text=True, bufsize=1)
        return self

    def request(self, **msg):
        self.p.stdin.write(json.dumps(msg, allow_nan=False) + "\n")
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError("BioMatter worker closed")
        reply = json.loads(line)
        if not reply["ok"]:
            raise RuntimeError(reply["error"])
        return reply["result"]

    def __exit__(self, exc_type, exc, tb):
        self.p.stdin.close()
        self.p.stdout.close()
        try:
            rc = self.p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.p.kill()
            self.p.wait()
            raise
        if rc and exc_type is None:
            raise RuntimeError(f"BioMatter worker returned {rc}")

class BrainAdapter:
    def __init__(self, native, bridge, ident, genome, arm):
        self.native = native
        self.bridge = bridge
        self.ident = ident
        self.arm = arm
        assert bridge.request(op="init", id=ident, seed=int(genome[:8], 16) or 1,
                              plastic=arm=="residual_plastic") is True

    def forward(self, observed):
        motor, h, x = self.native.forward(observed)
        u = self.bridge.request(op="step", id=self.ident, input=list(observed))
        assert len(u)==2 and all(math.isfinite(z) and -1<=z<=1 for z in u)
        if self.arm == "direct_frozen":
            return tuple(u), h, x
        return tuple(max(-1., min(1., a+.3*b)) for a,b in zip(motor,u)), h, x

def one(seed, seconds, arm):
    native = sim.Agent
    original_plan = sim.enc.fields.plan
    rng = random.Random((seed+1)*987641+35024)
    schedule, seen = [], {}
    start = time.monotonic()
    with (nullcontext(None) if arm=="native" else Bridge()) as bridge:
        class PilotFly(native):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                if bridge is not None:
                    self.brain = BrainAdapter(self.brain, bridge, self.individual.individual_id,
                                              self.individual.genome.fingerprint, arm)

        def plan(world, environment, index, horizon, count):
            for tick, _, energy in original_plan(world, environment, index, horizon, count):
                point = sim.random_birth_position(rng, world.blocked, (), tries=1000)
                assert point is not None
                schedule.append((tick, point, energy))
            return tuple(schedule)

        def observe(phase, t, living, species, transfers):
            for a in living:
                seen[a.individual.individual_id] = a
            return ()

        with patch.object(sim.enc.fields, "plan", plan), \
             patch.object(sim.m, "choices", new=lambda *args, **kwargs: ()), \
             patch.object(sim, "Agent", PilotFly):
            result = sim.episode(seed,48301,2,"off",horizon=seconds,physical_seconds=True,
                                 predators=0,prey_count=12,rare=False,food_multiplier=5,
                                 food_layout="clustered",hunt_observer=observe)
        assert not result["births"] and len(result["records"])==12
        assert all(v=="prey" for v in result["species"].values())
        stats = bridge.request(op="summary") if bridge is not None else {}
        if stats:
            assert len(stats)==12 and all(v["audits"]==2*v["calls"] for v in stats.values())
        if arm.endswith("frozen"):
            assert all(v["maxChange"]==0 for v in stats.values())
    calls = sum(s["calls"] for s in stats.values())
    responses = sum(s["motorNonzero"] for s in stats.values())
    row = dict(seed=seed, arm=arm, horizon=seconds, seconds=result["seconds"],
               alive=result["alive"], meals=result["meals"], gain=result["gain"],
               cost=result["cost"], energy=result["energy"], contacts=result["contacts"],
               distance=sum(a.distance for a in seen.values()),
               meals_per_energy=result["meals"]/result["cost"],
               wall_s=time.monotonic()-start, calls=calls, motor_nonzero=responses,
               motor_nonzero_fraction=responses/calls if calls else None,
               logical_neural_cost=sum(s["cost"] for s in stats.values()),
               max_weight_change=max((s["maxChange"] for s in stats.values()),default=None),
               records=result["records"], neural_stats=stats)
    print("BAI_LIFE01_ARM "+json.dumps({k:v for k,v in row.items() if k not in ("records","neural_stats")},sort_keys=True),flush=True)
    return row, schedule

def compare(seed, seconds):
    rows = []
    first = None
    for arm in ARMS:
        row, schedule = one(seed,seconds,arm)
        if first is None:
            first = schedule
        else:
            assert schedule==first, "food schedule changed"
        rows.append(row)
    return dict(seed=seed,horizon=seconds,schedule=first,rows=rows)

def aggregate(directory):
    data = [json.loads(p.read_text()) for p in Path(directory).rglob("seed-*.json")]
    assert sorted(d["seed"] for d in data)==list(SEALED)
    assert all(d["horizon"]==120 for d in data)
    rows=[r for d in data for r in d["rows"]]
    keys=("alive","meals","meals_per_energy","cost","distance","wall_s")
    means={a:{k:sum(r[k] for r in rows if r["arm"]==a)/len(SEALED) for k in keys} for a in ARMS}
    paired=[]
    for d in data:
        rr={r["arm"]:r for r in d["rows"]}
        paired.append(rr["residual_plastic"]["meals_per_energy"]-rr["residual_frozen"]["meals_per_energy"])
    m=sum(paired)/len(paired)
    se=math.sqrt(sum((x-m)**2 for x in paired)/(len(paired)-1)/len(paired))
    return dict(means=means,paired_plastic_minus_frozen_efficiency=m,approx_t95=[m-2.365*se,m+2.365*se],
                seed_differences=paired,rows=rows)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int)
    p.add_argument("--seconds",type=int)
    p.add_argument("--aggregate")
    p.add_argument("--out",required=True)
    a=p.parse_args()
    if a.aggregate:
        result=aggregate(a.aggregate)
        print("BAI_LIFE01_SUMMARY "+json.dumps({k:v for k,v in result.items() if k!="rows"}),flush=True)
    else:
        assert (a.seed,a.seconds)==(42411,20) or (a.seed in SEALED and a.seconds==120)
        result=compare(a.seed,a.seconds)
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2,allow_nan=False))
