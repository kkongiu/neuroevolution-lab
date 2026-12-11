"""Opt-in local sustained-contact motor intervention in original ecology."""
import argparse
import json
import math
import random
from pathlib import Path
from collections import Counter
from unittest.mock import patch
from neuroevolution import flyloop_r33b as sim

ARMS = ("native", "pause", "escape_persistent", "escape_resample")
DENSITIES = (12,)
SEEDS = tuple(range(42460, 42476))



def one(seed, seconds, arm, density):
    native = sim.Agent
    original_plan = sim.enc.fields.plan
    rng = random.Random((seed+1)*987641+35024)
    schedule, seen = [], {}

    class PilotFly(native):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            ident = self.individual.individual_id
            number = int(ident.split("-")[-1])
            self.choice = random.Random((seed+1)*76543+number*7919)
            self.audit = Counter()
            self.interval = None
            self.active = False
            self.protect_flags = []
            self.streak=0
            self.last_wall=False
            self.remaining=0
            self.sign=1
            self.wall_collisions = 0
            self.contact_steps = 0
            b=self.w.body
            self.initial=(self.individual.individual_id,b.x,b.y,b.heading,self.individual.genome.fingerprint,b.energy)
            self.cells={(math.floor(b.x/.6),math.floor(b.y/.6))}
            self.zero_steps=0

        def end_streak(self):
            if self.streak:
                self.audit["contact_episodes"]+=1
                self.audit["episodes_ge2"]+=int(self.streak>=2)
                self.audit["episodes_ge8"]+=int(self.streak>=8)
                self.audit["longest_streak"]=max(self.audit["longest_streak"],self.streak)
                self.streak=0

        def move_at(self,t,**kwargs):
            b=self.w.body
            self.audit["microsteps"]+=1
            sign=1 if self.choice.randrange(2) else -1
            if self.remaining and self.last_wall:
                self.remaining=0
                self.audit["wall_aborts"]+=1
            if arm!="native" and not self.remaining and self.streak>=2 and not self.last_wall:
                self.remaining=4
                self.sign=sign
                self.audit["triggers"]+=1
            self.active=bool(self.remaining)
            original=self.baseline
            if self.active:
                self.remaining-=1
                self.audit["intervention_steps"]+=1
                turn=original[1] if arm=="pause" else .8*(self.sign if arm=="escape_persistent" else sign)
                self.baseline=(0.,turn)
            h=b.heading
            try:
                result=super().move_at(t,**kwargs)
            finally:
                self.baseline=original
            if self.active:
                self.audit["intervention_heading_change"]+=abs(math.atan2(math.sin(b.heading-h),math.cos(b.heading-h)))
            return result

        def finish(self, old, st, contact):
            super().finish(old,st,contact)
            self.wall_collisions+=int(bool(st["collision"]))
            self.contact_steps+=int(bool(contact))
            self.last_wall=bool(st["collision"])
            b=self.w.body
            distance=math.hypot(b.x-old[0],b.y-old[1])
            self.cells.add((math.floor(b.x/.6),math.floor(b.y/.6)))
            self.zero_steps+=int(distance<=1e-9)
            if contact:
                self.streak+=1
            else:
                self.end_streak()
            if self.active:
                self.audit["intervention_displacement"]+=distance
                self.audit["intervention_contact"]+=int(bool(contact))
                self.audit["intervention_wall"]+=int(bool(st["collision"]))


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
                             predators=0,prey_count=density,rare=False,food_multiplier=5,
                             food_layout="clustered",hunt_observer=observe)
    assert not result["births"] and len(result["records"])==len(seen)==density
    assert all(v=="prey" for v in result["species"].values())
    assert result["energy_topup"]==0
    details=[]
    for ident,a in sorted(seen.items()):
        a.end_streak()
        details.append(dict(id=ident,meals=a.meals,gain=a.gain,cost=a.cost,
            distance=a.distance,wall_collisions=a.wall_collisions,contacts=a.contact_steps,
            audit=dict(a.audit),initial=a.initial,visited=len(a.cells),zero_steps=a.zero_steps))
    assert sum(d["contacts"] for d in details)==result["contacts"]
    row=dict(seed=seed,arm=arm,density=density,seconds=result["seconds"],alive=result["alive"],
             meals=result["meals"],gain=result["gain"],cost=result["cost"],energy=result["energy"],
             contacts=result["contacts"],efficiency=result["meals"]/result["cost"],
             supplied=result["supplied"],records=result["records"],details=details)
    for k in ("distance","wall_collisions","visited","zero_steps"):
        row[k]=sum(d[k] for d in details)
    total=Counter()
    for d in details: total.update(d["audit"])
    total["longest_streak"]=max(d["audit"].get("longest_streak",0) for d in details)
    row["audit"]=dict(total)
    ticks=max(1,total["microsteps"])
    row.update(initial=[d["initial"] for d in sorted(details,key=lambda d:int(d["id"].split("-")[-1]))],
        contact_fraction=row["contacts"]/ticks,wall_fraction=row["wall_collisions"]/ticks,
        path_per_tick=row["distance"]/ticks,zero_fraction=row["zero_steps"]/ticks,
        visited_per_founder=row["visited"]/density,path_per_founder=row["distance"]/density,
        meals_per_founder=row["meals"]/density,gain_per_founder=row["gain"]/density,cost_per_founder=row["cost"]/density,
        uptake=row["meals"]/max(1,row["supplied"]),survival=row["alive"]/density)
    for k in ("contact_episodes","episodes_ge2","episodes_ge8","longest_streak","triggers","intervention_steps","wall_aborts","intervention_displacement","intervention_heading_change"):
        row[k]=total.get(k,0)
    print("BAI_LIFE39_ARM "+json.dumps({k:v for k,v in row.items() if k not in ("records","details")},sort_keys=True),flush=True)
    return row,schedule


def compare(seed,seconds):
    rows=[];first=None;roster=None
    for density in DENSITIES:
        for arm in ARMS:
            row,schedule=one(seed,seconds,arm,density)
            if first is None:
                first=schedule
            else:
                assert first==schedule,"food schedule mismatch"
                assert row["supplied"]==rows[0]["supplied"] or row["seconds"]!=rows[0]["seconds"]
            if arm=="native":
                if roster is not None:
                    assert row["initial"][:len(roster)]==roster,"initial roster prefix mismatch"
                roster=row["initial"]
            else:
                assert row["initial"]==roster,"initial roster mismatch"
            rows.append(row)
    return dict(seed=seed,horizon=seconds,schedule=first,rows=rows)


def aggregate(directory):
    data=[json.loads(p.read_text()) for p in Path(directory).rglob("seed-*.json")]
    assert sorted(d["seed"] for d in data)==list(SEEDS)
    assert all(d["horizon"]==120 for d in data)
    by=[{r["arm"]:r for r in d["rows"]} for d in sorted(data,key=lambda d:d["seed"])]
    assert all(set(r)==set(ARMS) for r in by)
    keys=("alive","meals","gain","cost","efficiency","contacts","wall_collisions","distance","contact_fraction","wall_fraction","path_per_tick","zero_fraction","visited_per_founder","path_per_founder","meals_per_founder","gain_per_founder","cost_per_founder","uptake","survival","contact_episodes","episodes_ge2","episodes_ge8","longest_streak","triggers","intervention_steps","wall_aborts","intervention_displacement","intervention_heading_change")
    means={a:{k:sum(r[a][k] for r in by)/len(by) for k in keys} for a in ARMS}
    def interval(ds):
        m=sum(ds)/len(ds)
        se=math.sqrt(sum((x-m)**2 for x in ds)/(len(ds)-1)/len(ds))
        return dict(mean=m,ci=[m-2.131*se,m+2.131*se],differences=ds)
    def contrast(a,b,k,relative=False):
        return interval([(r[a][k]-r[b][k])/(max(1,r[b][k]) if relative else 1) for r in by])
    specs=[("native","contact_fraction",False),("native","zero_fraction",False),("native","path_per_tick",False),("pause","contact_fraction",False),
           ("native","efficiency",False),("native","meals",False),("native","cost",True),("native","survival",False),("native","wall_fraction",False)]
    primary={b+"/"+k:contrast("escape_persistent",b,k,rel) for b,k,rel in specs}
    gate_mechanics={b+"/"+k:(primary[b+"/"+k]["ci"][0]>0 if k=="path_per_tick" else primary[b+"/"+k]["ci"][1]<0) for b,k,_ in specs[:4]}
    gate_utility={}
    for b,k,_ in specs[4:]:
        name=b+"/"+k;lo,hi=primary[name]["ci"]
        gate_utility[name]=hi<.05 if k=="cost" else lo>=-1/12 if k=="survival" else hi<.01 if k=="wall_fraction" else lo>0
    exploratory={a+"/"+b+"/"+k:contrast(a,b,k) for a,b in (("pause","native"),("escape_resample","escape_persistent"),("escape_persistent","native")) for k in ("contact_fraction","zero_fraction","path_per_tick","efficiency","meals","longest_streak","episodes_ge8","visited_per_founder")}
    return dict(means=means,primary=primary,exploratory=exploratory,gate_mechanics=gate_mechanics,gate_utility=gate_utility,
        promote_mechanics=all(gate_mechanics.values()),promote_utility=all(gate_utility.values()),rows=[r for d in data for r in d["rows"]])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int)
    p.add_argument("--seconds",type=int)
    p.add_argument("--aggregate")
    p.add_argument("--out",required=True)
    a=p.parse_args()
    if a.aggregate:
        result=aggregate(a.aggregate)
        print("BAI_LIFE39_SUMMARY "+json.dumps({k:v for k,v in result.items() if k!="rows"},sort_keys=True),flush=True)
    else:
        assert (a.seed,a.seconds)==(42459,20) or (a.seed in SEEDS and a.seconds==120)
        result=compare(a.seed,a.seconds)
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2,allow_nan=False))
