"""Opt-in R36B spatial memory arbitration in unmodified continuous ecology."""
import argparse
import json
import math
import random
from pathlib import Path
from collections import Counter
from unittest.mock import patch
from neuroevolution import flyloop_r33b as sim
from neuroevolution.flyloop_r36b_memory import SearchMemory

ARMS = ("native", "strict_fixed", "broad_fixed", "broad_random_sign", "broad_half")
SEEDS = tuple(range(42440, 42448))


class Probe:
    def __init__(self, broad, seed):
        self.broad = broad
        self.rng = random.Random(seed)
        self.seen = {}
        self.meals = 0
        self.last_meal = 0.
        self.count = Counter()

    def choose(self,x,y,heading,energy,meals,near,collision,now):
        ttl,look,hunger,dry = (24.,.6,90.,1.) if self.broad else (12.,1.,70.,3.)
        def cell(x,y): return math.floor(x/.6),math.floor(y/.6)
        if meals != self.meals:
            self.meals=meals
            self.last_meal=now
            self.seen.clear()
        self.seen={k:t for k,t in self.seen.items() if now-t<ttl}
        self.seen[cell(x,y)]=now
        def recent(angle):
            angle+=heading
            k=cell(x+look*math.cos(angle),y+look*math.sin(angle))
            timestamp=self.seen.get(k)
            return 0. if timestamp is None else 1.-(now-timestamp)/ttl
        ahead,left,right=recent(0.),recent(math.pi/4),recent(-math.pi/4)
        bias=0.
        if self.broad:
            if min(left,right)<ahead:
                bias=.3 if left<right else -.3 if right<left else (.3 if self.rng.randrange(2) else -.3)
        else:
            if left<min(ahead,right): bias=.3
            if right<min(ahead,left): bias=-.3
        self.count["decisions"]+=1
        flags=(("hunger",energy>=hunger),("dry",now-self.last_meal<dry),("food",near),("collision",bool(collision)),("spatial",not bias))
        for key,flag in flags:
            self.count["marginal_"+key]+=int(flag)
        for key,flag in flags:
            if flag:
                self.count["excluded_"+key]+=1
                return 0.
        self.count["eligible"]+=1
        return bias


def one(seed, seconds, arm):
    native = sim.Agent
    original_plan = sim.enc.fields.plan
    rng = random.Random((seed+1)*987641+35024)
    schedule, seen = [], {}

    class PilotFly(native):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.reference = SearchMemory()
            ident = self.individual.individual_id
            number = int(ident.split("-")[-1])
            self.strict = Probe(False,(seed+1)*123457+number*7919)
            self.broad = Probe(True,(seed+1)*123457+number*7919)
            self.choice = random.Random((seed+1)*76543+number*7919)
            self.audit = Counter()
            self.interval = None
            self.active = False
            self.protect_flags = []
            self.wall_collisions = 0
            self.contact_steps = 0

        def flush(self):
            if self.interval is None:
                return
            x,y,h,selected=self.interval
            b=self.w.body
            self.audit["intervals"]+=1
            if selected:
                self.audit["selected_intervals"]+=1
                self.audit["selected_displacement"]+=math.hypot(b.x-x,b.y-y)
                self.audit["selected_heading_change"]+=abs(math.atan2(math.sin(b.heading-h),math.cos(b.heading-h)))
            self.audit["all_displacement"]+=math.hypot(b.x-x,b.y-y)
            self.interval=None

        def decide(self, food, snapshot, t, mode):
            self.flush()
            super().decide(food, snapshot, t, mode)
            b=self.w.body
            near=any(math.dist((b.x,b.y),p)<=.55 for p in food)
            args=(b.x,b.y,b.heading,b.energy,self.meals,near,b.prev_collision,t)
            strict=self.strict.choose(*args)
            assert strict==self.reference.choose(*args), "strict probe disagreement"
            broad=self.broad.choose(*args)
            bias=0.
            u,v=self.choice.random(),self.choice.randrange(2)
            if arm=="strict_fixed": bias=strict
            elif arm=="broad_fixed": bias=broad
            elif arm=="broad_random_sign" and broad: bias=.3 if v else -.3
            elif arm=="broad_half" and u<.5: bias=broad
            selected=bool(bias)
            self.active=selected
            self.interval=(b.x,b.y,b.heading,selected)
            if selected:
                self.audit["uses"]+=1
                speed,turn=self.baseline
                new=max(-1.,min(1.,turn+bias))
                self.audit["changed"]+=int(abs(new-turn)>1e-12)
                self.audit["clipped_no_change"]+=int(abs(new-turn)<=1e-12)
                self.baseline=speed,new

        def move_at(self,t,**kwargs):
            b=self.w.body
            prior=bool(b.prev_collision)
            self.protect_flags=[]
            # Delegate exactly to the original thermal/contact protection.
            original=sim.aq.c.protect
            def wrapped(*args,**kw):
                result=original(*args,**kw)
                self.protect_flags.append(bool(result[1]>0.))
                return result
            with patch.object(sim.aq.c,"protect",wrapped):
                result=super().move_at(t,**kwargs)
            self.audit["microsteps"]+=1
            if self.active:
                self.audit["selected_microsteps"]+=1
                self.audit["selected_prior_contact"]+=int(prior)
                self.audit["selected_thermal_urgent"]+=int(any(self.protect_flags))
            return result

        def finish(self, old, st, contact):
            super().finish(old,st,contact)
            self.wall_collisions+=int(bool(st["collision"]))
            self.contact_steps+=int(bool(contact))
            if self.active:
                self.audit["selected_wall_collision"]+=int(bool(st["collision"]))
                self.audit["selected_agent_contact"]+=int(bool(contact))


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
        a.flush()
        for probe in (a.strict,a.broad):
            c=probe.count
            assert c["decisions"]==c["eligible"]+sum(c["excluded_"+k] for k in ("hunger","dry","food","collision","spatial"))
        details.append(dict(id=ident,meals=a.meals,gain=a.gain,cost=a.cost,
            distance=a.distance,wall_collisions=a.wall_collisions,contacts=a.contact_steps,
            strict=dict(a.strict.count),broad=dict(a.broad.count),audit=dict(a.audit)))
    assert sum(d["contacts"] for d in details)==result["contacts"]
    row=dict(seed=seed,arm=arm,seconds=result["seconds"],alive=result["alive"],
             meals=result["meals"],gain=result["gain"],cost=result["cost"],energy=result["energy"],
             contacts=result["contacts"],efficiency=result["meals"]/result["cost"],
             supplied=result["supplied"],records=result["records"],details=details)
    for k in ("distance","wall_collisions"):
        row[k]=sum(d[k] for d in details)
    for group in ("strict","broad","audit"):
        total=Counter()
        for d in details: total.update(d[group])
        row[group]=dict(total)
    row["strict_rate"]=row["strict"].get("eligible",0)/max(1,row["strict"].get("decisions",0))
    row["broad_rate"]=row["broad"].get("eligible",0)/max(1,row["broad"].get("decisions",0))
    row["opportunities"]=row["strict" if arm=="strict_fixed" else "broad"].get("eligible",0)
    row["uses"]=row["audit"].get("uses",0)
    row["changed"]=row["audit"].get("changed",0)
    print("BAI_LIFE37_ARM "+json.dumps({k:v for k,v in row.items() if k not in ("records","details")},sort_keys=True),flush=True)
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
    keys=("alive","meals","gain","cost","efficiency","contacts","wall_collisions","distance","opportunities","uses","changed","strict_rate","broad_rate")
    means={a:{k:sum(r[a][k] for r in by)/len(by) for k in keys} for a in ARMS}
    counts={}
    for arm in ARMS:
        counts[arm]={}
        for group in ("strict","broad","audit"):
            c=Counter()
            for r in by: c.update(r[arm][group])
            counts[arm][group]=dict(c)
    def interval(ds):
        m=sum(ds)/len(ds)
        se=math.sqrt(sum((x-m)**2 for x in ds)/(len(ds)-1)/len(ds))
        return dict(mean=m,ci=[m-2.365*se,m+2.365*se],differences=ds)
    def contrast(b,k,relative=False):
        return interval([(r["broad_fixed"][k]-r[b][k])/(max(1,r[b][k]) if relative else 1) for r in by])
    activation=interval([r["native"]["broad_rate"]-r["native"]["strict_rate"] for r in by])
    a=counts["broad_fixed"]["audit"]
    gate_activation=dict(shadow_rate=activation["ci"][0]>0,mean_opportunities=means["broad_fixed"]["opportunities"]>=30,
        world_coverage=sum(r["broad_fixed"]["opportunities"]>=10 for r in by)>=6,
        changed_fraction=a.get("changed",0)/max(1,a.get("uses",0))>=.75)
    specs=[("native","efficiency",False),("native","meals",False),("native","cost",True),
           ("native","alive",False),("native","wall_collisions",True),("broad_random_sign","efficiency",False)]
    contrasts={b+"/"+k:contrast(b,k,relative) for b,k,relative in specs}
    gate_utility={}
    for b,k,_ in specs:
        name=b+"/"+k;lo,hi=contrasts[name]["ci"]
        gate_utility[name]=hi<.05 if k=="cost" else hi<.10 if k=="wall_collisions" else lo>=-1 if k=="alive" else lo>0
    return dict(means=means,counts=counts,activation=activation,contrasts=contrasts,
        gate_activation=gate_activation,gate_utility=gate_utility,
        promote_activation=all(gate_activation.values()),promote_utility=all(gate_utility.values()),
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
        print("BAI_LIFE37_SUMMARY "+json.dumps({k:v for k,v in result.items() if k!="rows"},sort_keys=True),flush=True)
    else:
        assert (a.seed,a.seconds)==(42439,20) or (a.seed in SEEDS and a.seconds==120)
        result=compare(a.seed,a.seconds)
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2,allow_nan=False))
