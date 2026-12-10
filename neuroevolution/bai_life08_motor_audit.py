"""LIFE08: read-only motor authority audit; verify exact native replay."""
import argparse,json,math,random,statistics,time
from pathlib import Path
from unittest.mock import patch
from neuroevolution import flyloop_r33b as sim

SEEDS=tuple(range(42461,42465))
AXES=("throttle","turn")
def clip(x):return max(-1.,min(1.,x))
def strength_bin(x):
    return "1" if x>=1. else "75_100" if x>=.75 else "25_75" if x>=.25 else "0_25"
def cue_bin(x):return "none" if x<1e-12 else "weak" if x<.25 else "strong"
def metrics(items):
    values=[v[0] for v in items if v[0] is not None]
    return dict(queries=len(items),valid=len(values),clipped=sum(v[1] for v in items),
                zero=sum(abs(v)<=1e-12 for v in values),reversed=sum(v < -1e-12 for v in values),
                mean_abs=sum(abs(v) for v in values)/len(values) if values else None,
                median_abs=statistics.median(map(abs,values)) if values else None)
def one(seed,audit):
    original_plan=sim.enc.fields.plan;original=sim.enc.dna.motor
    rng=random.Random((seed+1)*987641+35024)
    schedule=[];bins={};decisions={};calls=0
    def plan(world,environment,index,horizon,count):
        for tick,_,energy in original_plan(world,environment,index,horizon,count):
            point=sim.random_birth_position(rng,world.blocked,(),tries=1000)
            assert point is not None
            schedule.append((tick,point,energy))
        return tuple(schedule)
    def motor(genome,base,prox,light,odor,vision,wl,wo,eye,sensory):
        nonlocal calls
        args=(prox,light,odor,vision,wl,wo,eye,sensory)
        reference=original(genome,base,*args)
        if not audit:return reference
        calls+=1
        if genome.sensory in ("odor","soft"):
            fused,_=sim.enc.dna.aquarium.v.fuse(odor,vision,genome.sensory)
        else:fused,_=sim.enc.dna.braking.fuse(odor,vision,"additive")
        cue=tuple(max(wl*l,wo*o) for l,o in zip(light,fused))
        strength=max(0.,min(1.,1.2*max(cue)))
        b0="strength:"+strength_bin(strength)
        b1="food:"+cue_bin(max(*eye.pooled(odor),*eye.pooled(vision)))
        groups=("all",b0,b1)
        for group in groups:decisions[group]=decisions.get(group,0)+1
        for axis in (0,1):
            for direction in (-1.,1.):
                alt=list(base);alt[axis]=clip(alt[axis]+direction*.3)
                delta=alt[axis]-base[axis]
                output=original(genome,tuple(alt),*args)
                ratio=(output[0][axis]-reference[0][axis])/delta if abs(delta)>1e-12 else None
                clipped=abs(delta)<.3-1e-12
                if ratio is not None:assert math.isfinite(ratio)
                for group in groups:bins.setdefault(group+"/"+AXES[axis],[]).append((ratio,clipped))
        assert original(genome,base,*args)==reference
        return reference
    with patch.object(sim.enc.fields,"plan",plan),patch.object(sim.m,"choices",new=lambda *a,**kw:()),patch.object(sim.enc.dna,"motor",motor):
        result=sim.episode(seed,48301,2,"off",horizon=120,physical_seconds=True,
                           predators=0,prey_count=12,rare=False,food_multiplier=5,
                           food_layout="clustered")
    assert len(result["records"])==12 and not result["births"]
    return result,schedule,bins,decisions,calls

def run(seed):
    reference,plan,_,_,_=one(seed,False)
    result,plan2,bins,decisions,calls=one(seed,True)
    assert plan==plan2 and result==reference, "instrumentation altered native trajectory"
    assert calls>0
    assert sum(v for k,v in decisions.items() if k.startswith("strength:"))==calls
    assert sum(v for k,v in decisions.items() if k.startswith("food:"))==calls
    data=dict(seed=seed,calls=calls,decisions=decisions,groups={k:metrics(v) for k,v in sorted(bins.items())},
              meals=result["meals"],gain=result["gain"],cost=result["cost"],alive=result["alive"],
              contacts=result["contacts"],replay_equal=True)
    print("BAI_LIFE08_ROW "+json.dumps(data,sort_keys=True),flush=True)
    return data

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,required=True);p.add_argument("--out",required=True);a=p.parse_args()
    assert a.seed in SEEDS
    result=run(a.seed)
    Path(a.out).write_text(json.dumps(result,indent=2,allow_nan=False))
