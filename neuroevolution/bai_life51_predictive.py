"""LIFE51: prequential local observation prediction on paired native trajectories."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
from statistics import mean, stdev
from unittest.mock import patch
from neuroevolution import bai_life41_authority as life41
from neuroevolution import bai_life50_food_regimes as life50

sim=life41.sim
SEEDS=tuple(range(42640,42648))
MODELS=("global","reactive","static","decayed","sham")
WINDOWS=("all","revisit","switch")
PERIOD=4*sim.DT
SAMPLE=round(2/PERIOD)

class Predictor:
    def __init__(self,seed):
        self.p=.5
        self.last=None
        self.static={}
        self.decayed={}
        self.sham={}
        self.rng=random.Random(seed)
        self.last_time=None
    def read(self,table,k,t,decay):
        n,s,old=table.get(k,(0.,0.,t))
        if decay:
            f=2**(-(t-old)/20.)
            n,s=n*f,s*f
        return n,s
    def update(self,table,k,t,y,decay):
        n,s=self.read(table,k,t,decay)
        table[k]=(n+1,s+y,t)
    def step(self,t,x,y,label):
        k=(math.floor(x/3)%16,math.floor(y/3)%16)
        assert 0<=x<48 and 0<=y<48
        if self.last_time is not None:
            assert t>self.last_time
        p=self.p
        reactive=p
        if self.last is not None:
            old,px,py,obs=self.last
            if t-old<=6.00001 and math.hypot(x-px,y-py)<=1.2:
                reactive=(obs+2*p)/3
        def estimate(table,decay):
            n,s=self.read(table,k,t,decay)
            return (s+2*p)/(n+2)
        pred={"global":p,"reactive":reactive,"static":estimate(self.static,False),
              "decayed":estimate(self.decayed,True),"sham":estimate(self.sham,True)}
        revisit=k in self.static and self.last is not None and (
            math.hypot(x-self.last[1],y-self.last[2])>=.6 or t-self.last[0]>=4.-1e-8)
        self.update(self.static,k,t,label,False)
        self.update(self.decayed,k,t,label,True)
        sham_key=((k[0]+self.rng.randrange(16))%16,(k[1]+self.rng.randrange(16))%16)
        self.update(self.sham,sham_key,t,label,True)
        self.p=.95*p+.05*label
        self.last=(t,x,y,label)
        self.last_time=t
        assert all(0<=v<=1 for v in pred.values())
        return pred,revisit,k

def one(seed,seconds):
    base_one=life41.one
    original_agent=sim.Agent
    n=round(seconds/2)
    result={}
    rosters=[]
    for arm in ("sequential","shuffled"):
        meta={}
        samples=[]
        class Measured(original_agent):
            def __init__(self,*args,**kwargs):
                super().__init__(*args,**kwargs)
                ident=self.individual.individual_id
                self.pred=Predictor(seed*89317+int(ident.split("-")[-1])*7919)
            def decide(self,food,snapshot,t,mode):
                tick=round(t/PERIOD)
                if tick%SAMPLE==0:
                    b=self.w.body
                    label=int(any(math.hypot(x-b.x,y-b.y)<=1.2 for x,y in food))
                    p,revisit,k=self.pred.step(t,b.x,b.y,label)
                    samples.append(dict(id=self.individual.individual_id,t=t,x=b.x,y=b.y,
                                        cell=k,label=label,revisit=revisit,pred=p))
                super().decide(food,snapshot,t,mode)
        def run(measure):
            emitted=[]
            def assign(_,blocked,living,tries=1000):
                assert not living and tries==1000
                if not meta:
                    meta["centers"],meta["points"]=life50.schedules(seed,n,blocked)
                p=meta["points"][arm][len(emitted)]
                emitted.append(p)
                return p
            with patch.object(sim,"random_birth_position",assign),patch.object(sim,"Agent",Measured if measure else original_agent):
                row,schedule=base_one(seed,seconds,"native_pause",12)
            assert len(emitted)==n and tuple(item[1] for item in schedule)==tuple(emitted)
            return row,schedule
        row,schedule=run(True)
        ref,ref_schedule=run(False)
        assert schedule==ref_schedule
        assert all(row[k]==ref[k] for k in ("records","initial","meals","cost","gain","contacts",
                   "alive","supplied","distance","wall_collisions","zero_steps"))
        rosters.append(row["initial"])
        windows={w:[] for w in WINDOWS}
        for s in samples:
            if s["t"]<80.-1e-8: continue
            windows["all"].append(s)
            if s["revisit"]: windows["revisit"].append(s)
            if 80.-1e-8<=s["t"]<100.-1e-8 or 160.-1e-8<=s["t"]<180.-1e-8:
                windows["switch"].append(s)
        scores={}
        for w,ss in windows.items():
            scores[w]=dict(n=len(ss),positives=sum(s["label"] for s in ss),
                brier={m:mean((s["pred"][m]-s["label"])**2 for s in ss) if ss else None for m in MODELS})
        result[arm]=dict(scores=scores,samples=samples,schedule=schedule,centers=meta["centers"],
                         meals=row["meals"],alive=row["alive"])
    assert rosters[0]==rosters[1]
    a,b=(result[k]["schedule"] for k in ("sequential","shuffled"))
    assert [r[::2] for r in a]==[r[::2] for r in b]
    assert Counter(r[1] for r in a)==Counter(r[1] for r in b)
    return dict(seed=seed,arms=result)

def summary(rows):
    specs=[("revisit",m) for m in ("global","reactive","sham")]+[("switch","static"),("all","static")]
    def contrast(arm,w,model):
        ds=[]
        for r in rows:
            d=r["arms"][arm]["scores"][w]["brier"]
            if d[model] is not None:
                ds.append(d[model]-d["decayed"])
        avg=mean(ds) if ds else None
        # The sealed experiment has eight paired worlds. Missing worlds preclude promotion.
        ci=[avg-2.365*stdev(ds)/math.sqrt(8),avg+2.365*stdev(ds)/math.sqrt(8)] if len(ds)==8 else None
        return dict(n=len(ds),mean=avg,ci=ci,differences=ds)
    arms={}
    for arm in ("sequential","shuffled"):
        worlds=[r["arms"][arm]["scores"] for r in rows]
        exposure=sum(s["all"]["n"]>=100 and s["revisit"]["n"]>=30 and s["switch"]["n"]>=20 for s in worlds)
        contrasts={w+"/"+m:contrast(arm,w,m) for w,m in specs}
        gates={k:v["ci"] is not None and v["ci"][0]>(-.01 if k=="all/static" else 0.) for k,v in contrasts.items()}
        scores={w:dict(n=sum(s[w]["n"] for s in worlds),positives=sum(s[w]["positives"] for s in worlds),
          brier={m:mean(s[w]["brier"][m] for s in worlds if s[w]["brier"][m] is not None) if any(s[w]["brier"][m] is not None for s in worlds) else None for m in MODELS}) for w in WINDOWS}
        arms[arm]=dict(adequate_worlds=exposure,scores=scores,contrasts=contrasts,gates=gates,
                       promote=exposure>=6 and all(gates.values()))
    interaction={}
    for m in ("global","reactive","sham"):
        ds=[]
        for r in rows:
            a,b=(r["arms"][k]["scores"]["revisit"]["brier"] for k in ("sequential","shuffled"))
            if a[m] is not None and b[m] is not None:
                ds.append((a[m]-a["decayed"])-(b[m]-b["decayed"]))
        interaction[m]=dict(n=len(ds),mean=mean(ds) if ds else None,differences=ds)
    return dict(arms=arms,interaction=interaction,per_world=[dict(seed=r["seed"],arms={k:{x:y for x,y in v.items() if x not in ("samples","schedule","centers")} for k,v in r["arms"].items()}) for r in rows])

def self_test():
    p=Predictor(1)
    a,revisit,k=p.step(0.,1.,1.,1)
    assert all(v==.5 for v in a.values()) and not revisit
    b,revisit,k=p.step(2.,1.7,1.,1)
    assert revisit and b["static"]>b["global"] and b["decayed"]>b["global"]
    p.step(4.,1.,1.,0)
    n,s=p.read(p.decayed,k,24.,True)
    n0,s0=p.read(p.decayed,k,4.,True)
    assert abs(n-n0/2)<1e-10 and abs(s-s0/2)<1e-10
    q=Predictor(2)
    a,_,_=q.step(0.,1.,1.,0)
    assert all(v==.5 for v in a.values())
    assert q.p<.5

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int)
    p.add_argument("--seconds",type=int)
    p.add_argument("--aggregate",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    self_test()
    if a.aggregate:
        rows=[json.loads(f.read_text()) for f in a.aggregate.rglob("seed-*.json")]
        assert sorted(r["seed"] for r in rows)==list(SEEDS)
        r=summary(sorted(rows,key=lambda x:x["seed"]))
        print("BAI_LIFE51_SUMMARY "+json.dumps(r,allow_nan=False),flush=True)
    else:
        assert (a.seed,a.seconds)==(42639,100) or (a.seed in SEEDS and a.seconds==240)
        r=one(a.seed,a.seconds)
        print("BAI_LIFE51_WORLD "+json.dumps(summary([r]),allow_nan=False),flush=True)
    a.out.write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
