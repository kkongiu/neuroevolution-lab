"""LIFE05: normalized eligibility traces; original LIFE04 feature substrates."""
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

ARMS=("native","random_residual","conventional_80","conventional_95","conventional_99","bai_80","bai_95","bai_99")
SEALED=tuple(range(42441,42449))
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
    def __init__(self,seed,learn,decay=.8):
        assert decay in (.8,.95,.99)
        self.decay=decay
        self.trace_scale=1. if decay==.8 else (1-decay)/.2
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
                self.e[i][j]=self.decay*self.e[i][j]+((i==a)-p[i])*x[j]/17.*self.trace_scale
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

class Adapter:
    def __init__(self,native,actor,bridge,ident,arm,genome):
        self.native=native;self.actor=actor;self.bridge=bridge;self.ident=ident;self.arm=arm
        if bridge is not None:
            assert bridge.request(op="init",id=ident,seed=int(genome[:8],16) or 1)
    def forward(self,obs):
        motor,h,x=self.native.forward(obs)
        if self.arm.startswith("bai_"):
            features=self.bridge.request(op="step",id=self.ident,input=list(obs))
        elif self.arm.startswith("conventional_"):
            features=h
        else:features=[0.]*16
        bias=self.actor.choose(features)
        return tuple(clip(a+b) for a,b in zip(motor,bias)),h,x

def one(seed,seconds,arm):
    native=sim.Agent;original_plan=sim.enc.fields.plan
    rng=random.Random((seed+1)*987641+35024)
    schedule=[];seen={};middle=None
    start=time.monotonic()
    with (FeatureBridge() if arm.startswith("bai_") else nullcontext(None)) as bridge:
        class Fly(native):
            def __init__(self,*args,**kwargs):
                super().__init__(*args,**kwargs)
                self.actor=None
                self.previous=(0.,0.,0.)
                if arm!="native":
                    ident=self.individual.individual_id
                    aseed=int.from_bytes(hashlib.sha256(f"{seed}/{ident}/LIFE05".encode()).digest()[:8],"big")
                    self.actor=Actor(aseed,arm!="random_residual",int(arm[-2:])/100 if arm!="random_residual" else .8)
                    self.brain=Adapter(self.brain,self.actor,bridge,ident,arm,self.individual.genome.fingerprint)
            def settle(self):
                current=(self.gain,self.cost,self.damage)
                dg,dc,dd=(a-b for a,b in zip(current,self.previous))
                if self.actor is not None:self.actor.feedback((dg-dc-dd)/12.)
                self.previous=current
            def decide(self,food,snapshot,t,mode):
                self.settle()
                return super().decide(food,snapshot,t,mode)
        def plan(world,environment,index,horizon,count):
            for tick,_,energy in original_plan(world,environment,index,horizon,count):
                point=sim.random_birth_position(rng,world.blocked,(),tries=1000)
                assert point is not None
                schedule.append((tick,point,energy))
            return tuple(schedule)
        def observe(phase,t,living,species,transfers):
            nonlocal middle
            for a in living:seen[a.individual.individual_id]=a
            if phase=="start" and t>=seconds/2 and middle is None:
                middle=dict(gain=sum(a.gain for a in seen.values()),cost=sum(a.cost for a in seen.values()),alive=len(living))
            return ()
        with patch.object(sim.enc.fields,"plan",plan),patch.object(sim.m,"choices",new=lambda *a,**kw:()),patch.object(sim,"Agent",Fly):
            result=sim.episode(seed,48301,2,"off",horizon=seconds,physical_seconds=True,
                               predators=0,prey_count=12,rare=False,food_multiplier=5,
                               food_layout="clustered",hunt_observer=observe)
        assert not result["births"] and len(result["records"])==12 and len(seen)==12
        for a in seen.values():a.settle()
        actors={k:a.actor.stats() for k,a in seen.items() if a.actor is not None}
        neural=bridge.request(op="summary") if bridge else {}
        if neural:assert all(neural[k]["audits"]==2*sum(actors[k]["actions"]) for k in neural)
        if arm=="random_residual":assert all(a["max_weight"]==0 and a["updates"]==0 for a in actors.values())
        if actors and arm!="random_residual":assert all(a["updates"]==sum(a["actions"]) for a in actors.values())
    cost=result["cost"];gain=result["gain"]
    middle=middle or dict(gain=gain,cost=cost,alive=0)
    late_cost=cost-middle["cost"]
    row=dict(seed=seed,arm=arm,seconds=result["seconds"],alive=result["alive"],
             meals=result["meals"],gain=gain,cost=cost,efficiency=gain/cost,
             meals_per_energy=result["meals"]/cost,distance=sum(a.distance for a in seen.values()),
             contacts=result["contacts"],early_efficiency=middle["gain"]/middle["cost"] if middle["cost"] else None,
             late_efficiency=(gain-middle["gain"])/late_cost if late_cost>0 else None,
             midpoint_alive=middle["alive"],wall_s=time.monotonic()-start,
             updates=sum(a["updates"] for a in actors.values()),
             max_weight=max((a["max_weight"] for a in actors.values()),default=0.),
             actions=[sum(a["actions"][i] for a in actors.values()) for i in range(5)],
             logical_neural_cost=sum(s["cost"] for s in neural.values()),
             actor_stats=actors,neural_stats=neural,records=result["records"])
    print("BAI_LIFE05_ARM "+json.dumps({k:v for k,v in row.items() if k not in ("actor_stats","neural_stats","records")},sort_keys=True),flush=True)
    return row,schedule

def compare(seed,seconds):
    rows=[];first=None
    for arm in ARMS:
        row,schedule=one(seed,seconds,arm)
        if first is None:first=schedule
        else:assert first==schedule
        rows.append(row)
    return dict(seed=seed,horizon=seconds,rows=rows,schedule=first)

def aggregate(directory):
    data=[json.loads(p.read_text()) for p in Path(directory).rglob("seed-*.json")]
    assert sorted(d["seed"] for d in data)==list(SEALED)
    assert all(d["horizon"]==240 for d in data)
    rows=[r for d in data for r in d["rows"]]
    keys=("alive","meals","gain","cost","efficiency","meals_per_energy","distance","early_efficiency","late_efficiency","wall_s","updates","logical_neural_cost")
    means={a:{k:(sum(v)/len(v) if (v:=[r[k] for r in rows if r["arm"]==a and r[k] is not None]) else None) for k in keys} for a in ARMS}
    contrasts={}
    for treatment,control in (("conventional_95","conventional_80"),("bai_95","bai_80"),("conventional_99","conventional_80"),("bai_99","bai_80"),("bai_95","conventional_95"),("bai_95","random_residual"),("conventional_95","random_residual")):
        ds=[]
        for d in data:
            rr={r["arm"]:r for r in d["rows"]}
            ds.append(rr[treatment]["efficiency"]-rr[control]["efficiency"])
        m=sum(ds)/len(ds);se=math.sqrt(sum((x-m)**2 for x in ds)/(len(ds)-1)/len(ds))
        contrasts[treatment+"_vs_"+control]=dict(mean=m,ci=[m-2.365*se,m+2.365*se],differences=ds)
    return dict(means=means,contrasts=contrasts,rows=rows)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int);p.add_argument("--seconds",type=int)
    p.add_argument("--aggregate");p.add_argument("--out",required=True);a=p.parse_args()
    if a.aggregate:
        result=aggregate(a.aggregate)
        print("BAI_LIFE05_SUMMARY "+json.dumps({k:v for k,v in result.items() if k!="rows"}),flush=True)
    else:
        assert (a.seed,a.seconds)==(42440,20) or (a.seed in SEALED and a.seconds==240)
        result=compare(a.seed,a.seconds)
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2,allow_nan=False))
