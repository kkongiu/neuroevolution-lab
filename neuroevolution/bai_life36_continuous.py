"""Opt-in R36B spatial memory arbitration in unmodified continuous ecology."""
import argparse
import json
import math
import random
from pathlib import Path
from unittest.mock import patch
from neuroevolution import flyloop_r33b as sim
from neuroevolution.flyloop_r36b_memory import SearchMemory

ARMS = ("native", "fixed_memory", "random_memory", "adaptive_immediate", "adaptive_trace")
SEEDS = tuple(range(42430, 42438))


class Gate:
    def __init__(self, arm, seed):
        self.arm = arm
        self.rng = random.Random(seed)
        self.q = [0.] * 8
        self.trace = [0.] * 8
        self.previous = None
        self.gain = self.cost = 0.
        self.opportunities = self.uses = self.updates = 0

    def feedback(self, gain, cost):
        reward = ((gain-self.gain)-(cost-self.cost))/12.
        self.gain, self.cost = gain, cost
        if not self.arm.startswith("adaptive"):
            return
        old = self.q[:]
        for j, z in enumerate(self.trace):
            if z:
                self.q[j] += .2*z*(reward-old[j])
                self.updates += 1
        factor = .8 if self.arm == "adaptive_trace" else 0.
        self.trace = [z*factor for z in self.trace]

    def choose(self, energy, dry):
        self.opportunities += 1
        c = 2*int(energy < 50.) + int(dry >= 12.)
        u, v = self.rng.random(), self.rng.randrange(2)
        if self.arm == "fixed_memory":
            a = 1
        elif self.arm == "random_memory":
            a = v
        elif self.arm.startswith("adaptive"):
            a = v if u < .15 or abs(self.q[2*c]-self.q[2*c+1]) < 1e-12 else int(self.q[2*c+1] > self.q[2*c])
            self.trace[2*c+a] = 1.
        else:
            a = 0
        self.uses += a
        return a


def one(seed, seconds, arm):
    native = sim.Agent
    original_plan = sim.enc.fields.plan
    rng = random.Random((seed+1)*987641+35024)
    schedule, seen = [], {}

    class PilotFly(native):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.memory = SearchMemory()
            ident = self.individual.individual_id
            number = int(ident.split("-")[-1])
            self.gate = Gate(arm, (seed+1)*123457+number*7919)
            self.wall_collisions = 0
            self.contact_steps = 0

        def decide(self, food, snapshot, t, mode):
            super().decide(food, snapshot, t, mode)
            self.gate.feedback(self.gain, self.cost)
            if arm == "native":
                return
            b = self.w.body
            near = any(math.dist((b.x,b.y), p) <= .55 for p in food)
            bias = self.memory.choose(b.x,b.y,b.heading,b.energy,self.meals,near,b.prev_collision,t)
            if bias and self.gate.choose(b.energy,t-self.memory.last_meal):
                speed, turn = self.baseline
                self.baseline = speed, max(-1., min(1.,turn+bias))

        def finish(self, old, st, contact):
            super().finish(old, st, contact)
            self.wall_collisions += int(bool(st["collision"]))
            self.contact_steps += int(bool(contact))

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

    with patch.object(sim.enc.fields, "plan", plan), patch.object(sim.m,"choices",return_value=()), patch.object(sim,"Agent",PilotFly):
        result = sim.episode(seed,48301,2,"off",horizon=seconds,physical_seconds=True,
                             predators=0,prey_count=12,rare=False,food_multiplier=5,
                             food_layout="clustered",hunt_observer=observe)
    assert not result["births"] and len(result["records"])==len(seen)==12
    assert all(v=="prey" for v in result["species"].values())
    assert result["energy_topup"]==0
    details=[]
    for ident,a in sorted(seen.items()):
        a.gate.feedback(a.gain,a.cost)
        assert all(math.isfinite(x) for x in a.gate.q)
        assert a.gate.uses<=a.gate.opportunities
        details.append(dict(id=ident,meals=a.meals,gain=a.gain,cost=a.cost,
            distance=a.distance,wall_collisions=a.wall_collisions,contacts=a.contact_steps,
            opportunities=a.gate.opportunities,uses=a.gate.uses,updates=a.gate.updates,q=a.gate.q))
    assert sum(d["contacts"] for d in details)==result["contacts"]
    row=dict(seed=seed,arm=arm,seconds=result["seconds"],alive=result["alive"],
             meals=result["meals"],gain=result["gain"],cost=result["cost"],energy=result["energy"],
             contacts=result["contacts"],efficiency=result["meals"]/result["cost"],
             supplied=result["supplied"],records=result["records"],details=details)
    for k in ("distance","wall_collisions","opportunities","uses","updates"):
        row[k]=sum(d[k] for d in details)
    print("BAI_LIFE36_ARM "+json.dumps({k:v for k,v in row.items() if k not in ("records","details")},sort_keys=True),flush=True)
    return row,schedule


def compare(seed,seconds):
    rows=[];first=None
    for arm in ARMS:
        row,schedule=one(seed,seconds,arm)
        if first is None:
            first=schedule
        else:
            assert first==schedule,"food schedule mismatch"
            assert row["supplied"]==rows[0]["supplied"] or row["seconds"]!=rows[0]["seconds"]
        rows.append(row)
    return dict(seed=seed,horizon=seconds,schedule=first,rows=rows)


def aggregate(directory):
    data=[json.loads(p.read_text()) for p in Path(directory).rglob("seed-*.json")]
    assert sorted(d["seed"] for d in data)==list(SEEDS)
    assert all(d["horizon"]==120 for d in data)
    by=[{r["arm"]:r for r in d["rows"]} for d in sorted(data,key=lambda d:d["seed"])]
    assert all(set(r)==set(ARMS) for r in by)
    keys=("alive","meals","gain","cost","efficiency","contacts","wall_collisions","distance","opportunities","uses","updates")
    means={a:{k:sum(r[a][k] for r in by)/len(by) for k in keys} for a in ARMS}
    def contrast(b,k,relative=False):
        ds=[]
        for r in by:
            v=r["adaptive_trace"][k]-r[b][k]
            if relative: v/=max(1,r[b][k])
            ds.append(v)
        m=sum(ds)/len(ds)
        se=math.sqrt(sum((x-m)**2 for x in ds)/(len(ds)-1)/len(ds))
        return dict(mean=m,ci=[m-2.365*se,m+2.365*se],differences=ds)
    specs=[("native","efficiency",False),("native","meals",False),("native","cost",True),
           ("native","alive",False),("native","wall_collisions",True),
           ("fixed_memory","efficiency",False),("random_memory","efficiency",False),
           ("adaptive_immediate","efficiency",False)]
    contrasts={b+"/"+k:contrast(b,k,relative) for b,k,relative in specs}
    gate={}
    for b,k,_ in specs:
        name=b+"/"+k;lo,hi=contrasts[name]["ci"]
        gate[name]=hi<.05 if k=="cost" else hi<.10 if k=="wall_collisions" else lo>=-1 if k=="alive" else lo>0
    return dict(means=means,contrasts=contrasts,gate=gate,promote=all(gate.values()),
                rows=[r for d in data for r in d["rows"]])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int)
    p.add_argument("--seconds",type=int)
    p.add_argument("--aggregate")
    p.add_argument("--out",required=True)
    a=p.parse_args()
    if a.aggregate:
        result=aggregate(a.aggregate)
        print("BAI_LIFE36_SUMMARY "+json.dumps({k:v for k,v in result.items() if k!="rows"},sort_keys=True),flush=True)
    else:
        assert (a.seed,a.seconds)==(42429,20) or (a.seed in SEEDS and a.seconds==120)
        result=compare(a.seed,a.seconds)
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2,allow_nan=False))
