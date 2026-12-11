"""LIFE40: paired online contextual reward learner in original ecology."""
import argparse
import json
import math
import random
from pathlib import Path
from collections import Counter
from unittest.mock import patch
from neuroevolution import flyloop_r33b as sim

ARMS = ("native_pause", "random_action", "scalar_learner", "context_learner")
DENSITIES = (12,)
SEEDS = tuple(range(42480, 42496))



def one(seed, seconds, arm, density):
    native = sim.Agent
    original_plan = sim.enc.fields.plan
    rng = random.Random((seed+1)*987641+35024)
    schedule, seen = [], {}
    boundary = None

    class Capture:
        def __init__(self, brain):
            self.brain=brain
            self.observed=()
        def __getattr__(self,key):
            return getattr(self.brain,key)
        def forward(self,observed):
            self.observed=tuple(float(v) for v in observed)
            return self.brain.forward(observed)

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
            self.brain=Capture(self.brain)
            self.weights=None
            self.block=-1
            self.pending=None
            self.action=0
            self.last_meals=0
            self.last_meal=0.
            self.native_turn=0.
            self.cognitive=False

        def end_streak(self):
            if self.streak:
                self.audit["contact_episodes"]+=1
                self.audit["episodes_ge2"]+=int(self.streak>=2)
                self.audit["episodes_ge8"]+=int(self.streak>=8)
                self.audit["longest_streak"]=max(self.audit["longest_streak"],self.streak)
                self.streak=0

        def complete_block(self):
            if self.pending is None:
                return
            x,action,gain,cost,training=self.pending
            if training and arm.endswith("_learner"):
                w=self.weights[action]
                reward=((self.gain-gain)-(self.cost-cost))/12.
                prediction=sum(u*v for u,v in zip(w,x))
                self.weights[action]=[u+.2*(reward-prediction)*v for u,v in zip(w,x)]
                self.audit["updates"]+=1
                self.audit["reward_sum"]+=reward
            self.pending=None

        def decide(self,food,snapshot,t,mode):
            super().decide(food,snapshot,t,mode)
            b=self.w.body
            speed,turn=self.baseline
            self.native_turn=turn
            self.cognitive=False
            if self.meals!=self.last_meals:
                self.last_meals=self.meals
                self.last_meal=t
            block=int((t+1e-8)/4.)
            if block!=self.block:
                self.complete_block()
                self.block=block
                self.action=0
            u,v,w=self.choice.random(),self.choice.randrange(3),self.choice.random()
            training=t<180.-1e-8
            tag="train" if training else "late"
            near=any(math.dist((b.x,b.y),p)<=.55 for p in food)
            if b.energy>=90. or b.prev_collision or near or self.remaining:
                return
            self.audit[tag+"_eligible"]+=1
            if self.pending is None:
                raw=[1.,*self.brain.observed,speed,turn,b.energy/100.,min(20.,t-self.last_meal)/20.]
                raw=[max(-1.,min(1.,z)) for z in raw]
                if arm=="scalar_learner":
                    raw=[1.]
                norm=math.sqrt(sum(z*z for z in raw))
                x=[z/norm for z in raw]
                if self.weights is None:
                    self.weights=[[0.]*len(x) for _ in range(3)]
                assert len(self.weights[0])==len(x)
                if arm=="native_pause":
                    action=0
                elif arm=="random_action" or (training and u<.2):
                    action=v
                else:
                    values=[sum(z*f for z,f in zip(head,x)) for head in self.weights]
                    best=max(values)
                    ties=[i for i,z in enumerate(values) if abs(z-best)<1e-12]
                    action=ties[min(len(ties)-1,int(w*len(ties)))]
                self.action=action
                self.pending=(x,action,self.gain,self.cost,training)
                self.audit[tag+"_blocks"]+=1
                self.audit[tag+"_action_"+str(action)]+=1
            delta=(0.,-.3,.3)[self.action]
            new=max(-1.,min(1.,turn+delta))
            if abs(new-turn)>1e-12:
                self.audit[tag+"_changed"]+=1
                self.cognitive=True
                self.baseline=(speed,new)

        def move_at(self,t,**kwargs):
            b=self.w.body
            self.audit["microsteps"]+=1
            if self.remaining and self.last_wall:
                self.remaining=0
                self.audit["wall_aborts"]+=1
            if not self.remaining and self.streak>=2 and not self.last_wall:
                self.remaining=4
                self.audit["triggers"]+=1
            self.active=bool(self.remaining)
            original=self.baseline
            if self.active:
                self.remaining-=1
                self.audit["intervention_steps"]+=1
                self.baseline=(0.,self.native_turn)
            elif self.cognitive and (b.prev_collision or self.last_wall):
                self.baseline=(original[0],self.native_turn)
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
        nonlocal boundary
        for a in living:
            seen[a.individual.individual_id] = a
        if boundary is None and t>=180.-1e-8:
            boundary={k:sum(getattr(a,k) for a in seen.values()) for k in ("meals","gain","cost")}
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
        a.complete_block()
        assert a.weights is None or all(math.isfinite(z) for w in a.weights for z in w)
        details.append(dict(id=ident,meals=a.meals,gain=a.gain,cost=a.cost,
            distance=a.distance,wall_collisions=a.wall_collisions,contacts=a.contact_steps,
            audit=dict(a.audit),initial=a.initial,visited=len(a.cells),zero_steps=a.zero_steps,weights=a.weights))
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
    if boundary is None:
        boundary={k:row[k] for k in ("meals","gain","cost")}
    for k in ("meals","gain","cost"):
        row["late_"+k]=row[k]-boundary[k]
    row["late_efficiency"]=row["late_meals"]/row["late_cost"] if row["late_cost"]>0 else 0.
    for k in ("train_blocks","late_blocks","train_eligible","late_eligible","train_changed","late_changed","updates"):
        row[k]=total.get(k,0)
    row["weight_norm"]=sum(math.sqrt(sum(z*z for w in d["weights"] for z in w)) for d in details if d["weights"] is not None)/density
    print("BAI_LIFE40_ARM "+json.dumps({k:v for k,v in row.items() if k not in ("records","details")},sort_keys=True),flush=True)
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
            if arm=="native_pause":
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
    assert all(d["horizon"]==240 for d in data)
    by=[{r["arm"]:r for r in d["rows"]} for d in sorted(data,key=lambda d:d["seed"])]
    assert all(set(r)==set(ARMS) for r in by)
    keys=("alive","meals","gain","cost","efficiency","late_meals","late_gain","late_cost","late_efficiency","contact_fraction","wall_fraction","distance","zero_fraction","visited_per_founder","survival","train_blocks","late_blocks","train_eligible","late_eligible","train_changed","late_changed","updates","weight_norm")
    means={a:{k:sum(r[a][k] for r in by)/len(by) for k in keys} for a in ARMS}
    def contrast(b,k,relative=False):
        ds=[(r["context_learner"][k]-r[b][k])/(max(1,r[b][k]) if relative else 1) for r in by]
        m=sum(ds)/len(ds)
        se=math.sqrt(sum((x-m)**2 for x in ds)/(len(ds)-1)/len(ds))
        return dict(mean=m,ci=[m-2.131*se,m+2.131*se],differences=ds)
    specs=[("native_pause","late_efficiency",False),("random_action","late_efficiency",False),
           ("scalar_learner","late_efficiency",False),("native_pause","late_meals",False),
           ("native_pause","cost",True),("native_pause","survival",False),("native_pause","contact_fraction",False)]
    primary={b+"/"+k:contrast(b,k,rel) for b,k,rel in specs}
    gate={}
    for b,k,_ in specs:
        name=b+"/"+k;lo,hi=primary[name]["ci"]
        gate[name]=hi<.05 if k in ("cost","contact_fraction") else lo>=-1/12 if k=="survival" else lo>0
    m=means["context_learner"]
    exposure=dict(train=m["train_blocks"]>=120,late=m["late_blocks"]>=60,changed=m["late_changed"]>=30)
    return dict(means=means,primary=primary,gate_exposure=exposure,gate_performance=gate,
        promote=all(exposure.values()) and all(gate.values()),rows=[r for d in data for r in d["rows"]])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int)
    p.add_argument("--seconds",type=int)
    p.add_argument("--aggregate")
    p.add_argument("--out",required=True)
    a=p.parse_args()
    if a.aggregate:
        result=aggregate(a.aggregate)
        print("BAI_LIFE40_SUMMARY "+json.dumps({k:v for k,v in result.items() if k!="rows"},sort_keys=True),flush=True)
    else:
        assert (a.seed,a.seconds)==(42479,20) or (a.seed in SEEDS and a.seconds==240)
        result=compare(a.seed,a.seconds)
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2,allow_nan=False))
