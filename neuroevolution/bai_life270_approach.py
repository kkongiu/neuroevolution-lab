"""LIFE270: passive post-clearance first-step motion versus distance."""
import argparse
from collections import Counter
from itertools import product
import json
import math
from pathlib import Path
from statistics import median
from unittest.mock import patch

from neuroevolution import bai_life269_recontact as prior

SEEDS=range(310200,310232)
WORLDS=(56903,56921,56929)
CUTOFF=.002

def motion(before, after, key, peer):
    p,q=before[key],before[peer]
    a,b=after[key],after[peer]
    gap=math.dist(p,q)
    assert gap>0
    u=((q[0]-p[0])/gap,(q[1]-p[1])/gap)
    alignment=lambda displacement: sum(x*y for x,y in zip(displacement,u))
    focal=alignment((a[0]-p[0],a[1]-p[1]))
    other=-alignment((b[0]-q[0],b[1]-q[1]))
    return dict(gap=gap,closing=focal+other,focal_toward=focal,other_toward=other,
                proposed_gap=math.dist(a,b))

def observe(seed,world,horizon):
    log=prior.Audit()
    sim,base=prior.prior.prior.parent.SIM,prior.prior.prior.parent.prior.BASE_AGENT
    original_separate,original_move=sim.separate,base.move_at
    tick=None

    def move(a,t,**kwargs):
        nonlocal tick
        tick=round(t/prior.DT)
        return original_move(a,t,**kwargs)

    def separate(agents,old,collision_pairs=None):
        for k,r in log.active.items():
            if r["start"]!=tick:
                continue
            peer=r["at_clear"]["peer"]
            if peer is None:
                r["launch_motion"]=None
                continue
            after={a.individual.individual_id:(a.w.body.x,a.w.body.y) for a in agents}
            m=motion(old,after,k,peer)
            assert abs(m["gap"]-r["at_clear"]["peer_gap"])<1e-8
            r["launch_motion"]=m
        return original_separate(agents,old,collision_pairs)

    with patch.object(prior,"Audit",return_value=log),patch.object(sim,"separate",separate),patch.object(base,"move_at",move):
        raw,audit=prior.observe(seed,world,horizon)
    assert all("launch_motion" in r for ws in audit["recovery"].values() for r in ws)
    return raw,audit

def category(x):
    return "closing" if x>CUTOFF else "opening" if x< -CUTOFF else "steady"

def median_or_none(values):
    return median(values) if values else None

def rank_concordance(blocks,meals):
    # Exclude pairs from the same seed. Descriptive only; pairs still not independent.
    pairs=[(b,m) for b in blocks for m in meals if b["seed"]!=m["seed"]]
    rates={}
    for metric,sign in (("gap",-1),("closing",1)):
        rates[metric]=(sum(1 if sign*(b[metric]-m[metric])>0 else .5 if b[metric]==m[metric] else 0
                           for b,m in pairs)/len(pairs)) if pairs else None
    return dict(cross_seed_pairs=len(pairs),concordance=rates)

def summarize(rows):
    by_outcome=Counter()
    observations=[]
    for row in rows:
        for ws in row["audit"]["recovery"].values():
            for r in ws:
                outcome,ev=prior.prior.classify(r,3)
                by_outcome[outcome]+=1
                m=r["launch_motion"]
                if m is None:
                    continue
                observations.append(dict(seed=row["seed"],outcome=outcome,**m,
                    close=m["gap"]<=prior.NEAR_PEER,peer_tick=ev.get("peer"),blocked_tick=ev.get("blocked_again")))
    groups={}
    for name in sorted(by_outcome):
        rr=[r for r in observations if r["outcome"]==name]
        groups[name]=dict(all_windows=by_outcome[name],with_geometry=len(rr),seeds=len({r["seed"] for r in rr}),
            closing_categories=Counter(category(r["closing"]) for r in rr),
            gap_median=median_or_none([r["gap"] for r in rr]),
            closing_median=median_or_none([r["closing"] for r in rr]),
            immediate_contact=sum(r["peer_tick"]==0 for r in rr),
            later_contact=sum(r["peer_tick"] is not None and r["peer_tick"]>0 for r in rr))
    # Headline comparison conditions on near peers and omits mechanically immediate impacts.
    near=[r for r in observations if r["close"] and r["peer_tick"]!=0]
    b=[r for r in near if r["outcome"]=="block_first"]
    m=[r for r in near if r["outcome"]=="meal_first"]
    return dict(episodes=len(rows),seeds=len({r["seed"] for r in rows}),windows=sum(by_outcome.values()),
                with_geometry=len(observations),groups=groups,
                near_next_ticks=dict(block_windows=len(b),meal_windows=len(m),block_seeds=len({r["seed"] for r in b}),
                    meal_seeds=len({r["seed"] for r in m}),blocks_closing=sum(category(r["closing"])=="closing" for r in b),
                    meals_closing=sum(category(r["closing"])=="closing" for r in m),**rank_concordance(b,m)),
                skipped_overlaps=sum(r["audit"]["overlaps_skipped"] for r in rows),
                behavior_changed=False,training=False,promotion=False)

def smoke():
    p={'a':(0.,0.),'b':(1.,0.)}
    m=motion(p,{'a':(.1,.2),'b':(.9,.2)},'a','b')
    assert abs(m["closing"]-.2)<1e-10 and abs(m["proposed_gap"]-.8)<1e-10
    assert motion(p,{'a':(.1,0.),'b':(1.1,0.)},'b','a')["closing"] < CUTOFF
    assert not set(SEEDS)&set(prior.SEEDS) and not set(WORLDS)&set(prior.WORLDS)
    # This pinned LIFE269 fixture contains a real clearance and recontact.
    a,c=observe(309209,56807,720)
    b,d=prior.observe(309209,56807,720)
    assert a==b
    fields=[r.pop("launch_motion") for ws in c["recovery"].values() for r in ws]
    assert fields and any(x is not None for x in fields)
    assert c==d
    print("LIFE270 motion projections and exact LIFE269 trace parity passed",flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("test","run"))
    if parser.parse_args().mode=="test":
        return smoke()
    rows=[]
    for s,w in product(SEEDS,WORLDS):
        _,a=observe(s,w,prior.HORIZON)
        rows.append(dict(seed=s,world=w,audit=a))
    summary=summarize(rows)
    out=Path("life270-output")
    out.mkdir(exist_ok=True)
    for name,obj in (("summary",summary),("worlds",rows)):
        (out/(name+".json")).write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    print(json.dumps(summary),flush=True)

if __name__=="__main__":
    main()
