"""LIFE10: paired source relocation, with post-switch learning freeze controls."""
import argparse
from contextlib import nullcontext
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import time
from unittest.mock import patch
from neuroevolution import flyloop_r33b as sim
from neuroevolution.bai_life01 import Bridge

ARMS=("native","random_post","raw_post","bai_post","raw_frozen_post","bai_frozen_post")
CONDITIONS=("static","shift")
SEALED=tuple(range(42501,42509))
ACTIONS=((0.,0.),(.3,0.),(-.3,0.),(0.,.3),(0.,-.3))
def clip(x,lo=-1.,hi=1.):
    return min(hi,max(lo,x))
class FeatureBridge(Bridge):
    def __enter__(self):
        worker=Path(__file__).with_name("bai_life04_worker.js")
        self.p=subprocess.Popen(["node",str(worker)],stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE,text=True,bufsize=1)
        return self

class Actor:
    def __init__(self,seed,learn):
        self.rng=random.Random(seed)
        self.learn=learn
        self.w=[[0.]*17 for _ in ACTIONS]
        self.e=[[0.]*17 for _ in ACTIONS]
        self.baseline=0.
        self.pending=False
        self.updates=0
        self.count=[0]*5
        self.reward_sum=0.
    def choose(self,features):
        assert len(features)==16 and all(math.isfinite(x) and abs(x)<=1.000001 for x in features)
        x=[clip(v) for v in features]+[1.]
        logits=[sum(a*b for a,b in zip(w,x)) for w in self.w]
        m=max(logits)
        p=[math.exp(v-m) for v in logits]
        total=sum(p);p=[v/total for v in p]
        u=self.rng.random();acc=0.;a=4
        for i,v in enumerate(p):
            acc+=v
            if u<acc:
                a=i;break
        self.count[a]+=1
        for i in range(5):
            for j in range(17):
                self.e[i][j]=.8*self.e[i][j]+((i==a)-p[i])*x[j]/17.
        self.pending=True
        return ACTIONS[a]
    def feedback(self,r):
        if not self.pending:return
        r=clip(r);adv=r-self.baseline
        if self.learn:
            for i in range(5):
                for j in range(17):
                    self.w[i][j]=clip(self.w[i][j]+.08*adv*self.e[i][j],-2.,2.)
            self.updates+=1
        self.baseline=.98*self.baseline+.02*r
        self.reward_sum+=r;self.pending=False
    def stats(self):
        return dict(actions=self.count,updates=self.updates,reward_sum=self.reward_sum,
                    max_weight=max(abs(v) for w in self.w for v in w))

class Tap:
    def __init__(self,native,owner):
        self.native=native
        self.owner=owner
    def forward(self,obs):
        self.owner.observed=tuple(obs)
        return self.native.forward(obs)

def one(seed,seconds,arm,condition):
    native=sim.Agent;original_plan=sim.enc.fields.plan;original_motor=sim.enc.dna.motor
    current=None
    rng=random.Random((seed+1)*987641+35024)
    schedule=[];seen={};middle=None;early_post=None
    sites=[];relocated=None;first_post_meal=None
    start=time.monotonic()
    with (FeatureBridge() if arm.startswith("bai_") else nullcontext(None)) as bridge:
        class Fly(native):
            def __init__(self,*args,**kwargs):
                super().__init__(*args,**kwargs)
                self.actor=None;self.freeze_updates=None
                self.previous=(0.,0.,0.)
                self.observed=None;self.lag=[0.]*8
                self.feature_calls=0;self.feature_nonzero=0;self.input_nonzero=0;self.input_change=0;self.last_input=None
                self.authority_calls=0;self.authority_sum=0.;self.authority_zero=0;self.authority_reverse=0;self.neutral_checks=0
                if arm!="native":
                    ident=self.individual.individual_id
                    aseed=int.from_bytes(hashlib.sha256(f"{seed}/{ident}/LIFE10".encode()).digest()[:8],"big")
                    self.actor=Actor(aseed,not arm.startswith("random_"))
                    self.brain=Tap(self.brain,self)
                    if bridge is not None:assert bridge.request(op="init",id=ident,seed=int(self.individual.genome.fingerprint[:8],16) or 1)
            def settle(self):
                current=(self.gain,self.cost,self.damage)
                dg,dc,dd=(a-b for a,b in zip(current,self.previous))
                if self.actor is not None:self.actor.feedback((dg-dc-dd)/12.)
                self.previous=current
            def decide(self,food,snapshot,t,mode):
                nonlocal current,relocated
                if t>=seconds/2 and relocated is None:
                    assert len(sites)==2
                    relocated=len(food) if condition=="shift" else 0
                    if condition=="shift":
                        food[:]=[sites[1] for _ in food]
                self.settle()
                if "_frozen_" in arm and t>=seconds/2 and self.freeze_updates is None:
                    self.freeze_updates=self.actor.updates
                    self.actor.learn=False
                if current is not None:raise AssertionError("nested decision")
                current=self
                try:return super().decide(food,snapshot,t,mode)
                finally:current=None
        def motor(genome,base,prox,light,odor,vision,wl,wo,eye,sensory):
            a=current
            if a is not None and a.actor is not None:
                assert a.observed is not None and len(a.observed)==8
                o=tuple(eye.pooled(odor));v=tuple(eye.pooled(vision))
                assert len(o)==len(v)==3
                x=[a.observed[0],*o,*v,a.observed[-1]]
                assert len(x)==8 and all(math.isfinite(z) for z in x)
                x=[clip(z) for z in x]
                if arm.startswith("bai_"):features=bridge.request(op="step",id=a.individual.individual_id,input=x)
                elif arm.startswith("raw_"):features=x+a.lag
                else:features=[0.]*16
                a.lag=x[:];a.feature_calls+=1
                a.feature_nonzero+=sum(abs(z)>1e-12 for z in features)
                a.input_nonzero+=sum(abs(z)>1e-12 for z in x[1:])
                if a.last_input is not None:a.input_change+=int(x!=a.last_input)
                a.last_input=x[:]
                bias=a.actor.choose(features)
                args=(prox,light,odor,vision,wl,wo,eye,sensory)
                reference=original_motor(genome,base,*args)
                if arm.endswith("_pre"):
                    result=original_motor(genome,tuple(clip(z+b) for z,b in zip(base,bias)),*args)
                else:
                    _,raw,_,alpha=reference
                    corrected=tuple(clip(z+b) for z,b in zip(raw,bias))
                    limit=sim.enc.dna.cap(genome,vision,corrected[1])
                    result=((min(corrected[0],limit),corrected[1]),corrected,limit,alpha)
                    if bias==(0.,0.):
                        assert result==reference
                        a.neutral_checks+=1
                assert all(math.isfinite(z) and -1.<=z<=1. for z in result[0])
                if bias!=(0.,0.):
                    axis=0 if bias[0]!=0. else 1
                    transfer=(result[0][axis]-reference[0][axis])/bias[axis]
                    a.authority_calls+=1;a.authority_sum+=abs(transfer)
                    a.authority_zero+=int(abs(transfer)<=1e-12)
                    a.authority_reverse+=int(transfer < -1e-12)
                return result
            return original_motor(genome,base,prox,light,odor,vision,wl,wo,eye,sensory)
        def plan(world,environment,index,horizon,count):
            first=sim.random_birth_position(rng,world.blocked,(),tries=1000)
            assert first is not None
            for _ in range(1000):
                second=sim.random_birth_position(rng,world.blocked,(),tries=1000)
                if second is not None and math.dist(first,second)>=10.:break
            else:raise AssertionError("no distant source")
            sites.extend((first,second))
            for tick,_,energy in original_plan(world,environment,index,horizon,count):
                changed=(tick*2//10)*sim.DT>=seconds/2
                point=second if condition=="shift" and changed else first
                schedule.append((tick,point,energy))
            return tuple(schedule)
        def observe(phase,t,living,species,transfers):
            nonlocal middle,early_post,first_post_meal
            for a in living:seen[a.individual.individual_id]=a
            if phase=="start":
                snap=dict(gain=sum(a.gain for a in seen.values()),cost=sum(a.cost for a in seen.values()),alive=len(living),meals=sum(a.meals for a in seen.values()))
                if t>=seconds/2 and middle is None:middle=snap
                if middle is not None and t>=seconds/2:
                    if first_post_meal is None and snap["meals"]>middle["meals"]:first_post_meal=t-seconds/2
                    if early_post is None and t>=seconds/2+min(30.,seconds/4):early_post=snap
            return ()
        with patch.object(sim.enc.fields,"plan",plan),patch.object(sim.m,"choices",new=lambda *a,**kw:()),patch.object(sim,"Agent",Fly),patch.object(sim.enc.dna,"motor",motor):
            result=sim.episode(seed,48301,2,"off",horizon=seconds,physical_seconds=True,
                               predators=0,prey_count=12,rare=False,food_multiplier=5,
                               food_layout="clustered",hunt_observer=observe)
        assert not result["births"] and len(result["records"])==12 and len(seen)==12
        for a in seen.values():a.settle()
        actors={k:a.actor.stats() for k,a in seen.items() if a.actor is not None}
        calls=sum(a.feature_calls for a in seen.values())
        feature_nonzero=sum(a.feature_nonzero for a in seen.values())
        input_nonzero=sum(a.input_nonzero for a in seen.values())
        input_change=sum(a.input_change for a in seen.values())
        assert calls==sum(sum(a["actions"]) for a in actors.values())
        neural=bridge.request(op="summary") if bridge else {}
        if neural:assert all(neural[k]["audits"]==2*sum(actors[k]["actions"]) for k in neural)
        if arm.startswith("random_"):assert all(a["max_weight"]==0 and a["updates"]==0 for a in actors.values())
        if actors and "_frozen_" in arm:
            for k,a in seen.items():
                expected=a.freeze_updates if a.freeze_updates is not None else sum(actors[k]["actions"])
                assert actors[k]["updates"]==expected
        elif actors and not arm.startswith("random_"):assert all(a["updates"]==sum(a["actions"]) for a in actors.values())
    authority_calls=sum(a.authority_calls for a in seen.values())
    authority_sum=sum(a.authority_sum for a in seen.values())
    authority_zero=sum(a.authority_zero for a in seen.values())
    authority_reverse=sum(a.authority_reverse for a in seen.values())
    neutral_checks=sum(a.neutral_checks for a in seen.values())
    if actors:
        assert authority_calls==sum(sum(a["actions"][1:]) for a in actors.values())
        if arm.endswith("_post"):assert neutral_checks==sum(a["actions"][0] for a in actors.values())
    cost=result["cost"];gain=result["gain"]
    middle=middle or dict(gain=gain,cost=cost,alive=0,meals=result["meals"])
    early_post=early_post or dict(gain=gain,cost=cost,alive=result["alive"],meals=result["meals"])
    late_cost=cost-middle["cost"]
    row=dict(seed=seed,arm=arm,condition=condition,seconds=result["seconds"],alive=result["alive"],
             sites=sites,relocated_units=relocated,pre_meals=middle["meals"],post_meals=result["meals"]-middle["meals"],
             early_post_meals=early_post["meals"]-middle["meals"],first_post_meal_s=first_post_meal,
             meals=result["meals"],gain=gain,cost=cost,efficiency=gain/cost,
             meals_per_energy=result["meals"]/cost,distance=sum(a.distance for a in seen.values()),
             contacts=result["contacts"],early_efficiency=middle["gain"]/middle["cost"] if middle["cost"] else None,
             late_efficiency=(gain-middle["gain"])/late_cost if late_cost>0 else None,
             midpoint_alive=middle["alive"],wall_s=time.monotonic()-start,
             updates=sum(a["updates"] for a in actors.values()),
             max_weight=max((a["max_weight"] for a in actors.values()),default=0.),
             actions=[sum(a["actions"][i] for a in actors.values()) for i in range(5)],
             logical_neural_cost=sum(s["cost"] for s in neural.values()),
             feature_calls=calls,feature_nonzero_fraction=feature_nonzero/(16*calls) if calls else None,
             input_nonzero_fraction=input_nonzero/(7*calls) if calls else None,
             input_change_fraction=input_change/calls if calls else None,
             authority_calls=authority_calls,authority_mean=authority_sum/authority_calls if authority_calls else None,
             authority_zero_fraction=authority_zero/authority_calls if authority_calls else None,
             authority_reverse=authority_reverse,neutral_checks=neutral_checks,
             actor_stats=actors,neural_stats=neural,records=result["records"])
    print("BAI_LIFE10_ARM "+json.dumps({k:v for k,v in row.items() if k not in ("actor_stats","neural_stats","records")},sort_keys=True),flush=True)
    return row,schedule

def compare(seed,seconds):
    rows=[];schedules={}
    for condition in CONDITIONS:
        for arm in ARMS:
            row,schedule=one(seed,seconds,arm,condition)
            if condition in schedules:assert schedules[condition]==schedule
            else:schedules[condition]=schedule
            rows.append(row)
    assert [(t,e) for t,p,e in schedules["static"]]==[(t,e) for t,p,e in schedules["shift"]]
    assert [(t,p,e) for t,p,e in schedules["static"] if (t*2//10)*sim.DT<seconds/2]==[(t,p,e) for t,p,e in schedules["shift"] if (t*2//10)*sim.DT<seconds/2]
    for arm in ARMS:
        pair=[r for r in rows if r["arm"]==arm]
        for k in ("pre_meals","midpoint_alive","early_efficiency"):assert pair[0][k]==pair[1][k],(arm,k)
    for condition in CONDITIONS:
        rr={r["arm"]:r for r in rows if r["condition"]==condition}
        for active,frozen in (("raw_post","raw_frozen_post"),("bai_post","bai_frozen_post")):
            for k in ("pre_meals","midpoint_alive","early_efficiency"):assert rr[active][k]==rr[frozen][k],(condition,k)
    return dict(seed=seed,horizon=seconds,rows=rows,schedules=schedules)

def aggregate(directory):
    data=[json.loads(p.read_text()) for p in Path(directory).rglob("seed-*.json")]
    assert sorted(d["seed"] for d in data)==list(SEALED)
    assert all(d["horizon"]==240 for d in data)
    rows=[r for d in data for r in d["rows"]]
    keys=("alive","meals","efficiency","pre_meals","post_meals","early_post_meals","early_efficiency","late_efficiency","authority_mean","logical_neural_cost")
    means={}
    for c in CONDITIONS:
        means[c]={}
        for a in ARMS:
            rr=[r for r in rows if r["condition"]==c and r["arm"]==a]
            assert len(rr)==len(SEALED)
            means[c][a]={k:(sum(v)/len(v) if (v:=[r[k] for r in rr if r[k] is not None]) else None) for k in keys}
            means[c][a]["post_meal_found_fraction"]=sum(r["first_post_meal_s"] is not None for r in rr)/len(rr)
    contrasts={}
    for a,b in (("bai_post","bai_frozen_post"),("raw_post","raw_frozen_post"),("bai_post","raw_post"),("bai_post","native"),("bai_post","random_post")):
        for metric in ("post_meals","early_post_meals","late_efficiency"):
            for c in ("static","shift","difference_in_differences"):
                ds=[]
                for d in data:
                    rr={(r["condition"],r["arm"]):r for r in d["rows"]}
                    def diff(q):
                        x,y=rr[q,a][metric],rr[q,b][metric]
                        return None if x is None or y is None else x-y
                    x,y=diff("shift"),diff("static")
                    value=x if c=="shift" else y if c=="static" else None if x is None or y is None else x-y
                    if value is not None:ds.append(value)
                m=sum(ds)/len(ds) if ds else None
                se=math.sqrt(sum((x-m)**2 for x in ds)/(len(ds)-1)/len(ds)) if len(ds)==8 else None
                contrasts[f"{a}_vs_{b}/{metric}/{c}"]=dict(mean=m,n=len(ds),ci=[m-2.365*se,m+2.365*se] if se is not None else None,differences=ds)
    return dict(means=means,contrasts=contrasts,rows=rows)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int);p.add_argument("--seconds",type=int)
    p.add_argument("--aggregate");p.add_argument("--out",required=True);a=p.parse_args()
    if a.aggregate:
        result=aggregate(a.aggregate)
        print("BAI_LIFE10_SUMMARY "+json.dumps({k:v for k,v in result.items() if k!="rows"}),flush=True)
    else:
        assert (a.seed,a.seconds)==(42500,20) or (a.seed in SEALED and a.seconds==240)
        result=compare(a.seed,a.seconds)
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2,allow_nan=False))
