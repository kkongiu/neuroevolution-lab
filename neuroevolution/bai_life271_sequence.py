"""LIFE271: passive movement history before frozen post-clearance landmarks."""
import argparse
from collections import Counter
from itertools import product
import json
import math
from pathlib import Path
from statistics import median
from unittest.mock import patch
from neuroevolution import bai_life270_approach as previous

prior=previous.prior
DT=prior.DT
SEEDS=range(311200,311248)
WORLDS=(57037,57041,57047)
LANDMARKS=(.2,.4)
PREFIX=max(round(t/DT) for t in LANDMARKS)

def observe(seed,world,horizon):
    log=prior.Audit()
    sim,base=prior.prior.prior.parent.SIM,prior.prior.prior.parent.prior.BASE_AGENT
    original_separate,original_move=sim.separate,base.move_at
    tick=None
    def move(a,t,**kwargs):
        nonlocal tick
        tick=round(t/DT)
        return original_move(a,t,**kwargs)
    def separate(agents,old,collision_pairs=None):
        pending=[]
        after={a.individual.individual_id:(a.w.body.x,a.w.body.y) for a in agents}
        for k,r in log.active.items():
            offset=tick-r["start"]
            if offset==0:
                r["motion_prefix"]=[]
                peer=r["at_clear"]["peer"]
                r["launch_motion"]=previous.motion(old,after,k,peer) if peer else None
                if peer:
                    assert abs(r["launch_motion"]["gap"]-r["at_clear"]["peer_gap"])<1e-8
            if 0<=offset<PREFIX:
                peer=r["at_clear"]["peer"]
                if peer is not None and k in old and peer in old and k in after and peer in after and math.dist(old[k],old[peer])>0:
                    m=previous.motion(old,after,k,peer)
                    pending.append((r,k,peer,offset,m))
        result=original_separate(agents,old,collision_pairs)
        final={a.individual.individual_id:(a.w.body.x,a.w.body.y) for a in agents}
        for r,k,peer,offset,m in pending:
            r["motion_prefix"].append(dict(tick=offset,**m,actual_gap=math.dist(final[k],final[peer])))
        return result
    with patch.object(prior,"Audit",return_value=log),patch.object(sim,"separate",separate),patch.object(base,"move_at",move):
        raw,audit=prior.observe(seed,world,horizon)
    assert all("motion_prefix" in r and "launch_motion" in r for ws in audit["recovery"].values() for r in ws)
    return raw,audit

def prefix(e,seconds):
    """Use only fully observed previous ticks and no outcome/contact before prediction."""
    n=round(seconds/DT)
    first=e["first"]
    if min(first.get("meal",math.inf),first.get("blocked_again",math.inf))<n:
        return "prior_outcome",None
    if e["follow_ticks"]<n:
        return "short_follow",None
    if first.get("contact",math.inf)<n:
        return "prior_contact",None
    rows=[r for r in e["motion_prefix"] if r["tick"]<n]
    if [r["tick"] for r in rows]!=list(range(n)):
        return "missing_geometry",None
    if rows[0]["gap"]>prior.NEAR_PEER:
        return "distant_at_clear",None
    return "eligible",dict(initial_gap=rows[0]["gap"],last_gap=rows[-1]["actual_gap"],
        net_closing=rows[0]["gap"]-rows[-1]["actual_gap"],projected_closing=sum(r["closing"] for r in rows),
        closing_steps=sum(r["closing"]>previous.CUTOFF for r in rows),
        first_closing=rows[0]["closing"])

def concordance(blocks,meals):
    # Descriptive, not independent samples: omit comparisons within the same seed.
    pairs=[(a,b) for a in blocks for b in meals if a["seed"]!=b["seed"]]
    metrics={}
    for k,sign in [("initial_gap",-1),("last_gap",-1),("net_closing",1),("projected_closing",1),("closing_steps",1),("first_closing",1)]:
        metrics[k]=sum(1 if sign*(a[k]-b[k])>0 else .5 if a[k]==b[k] else 0 for a,b in pairs)/len(pairs) if pairs else None
    return dict(pairs=len(pairs),metrics=metrics)

def summarize(rows):
    out={}
    all_windows=[(r["seed"],r["world"],e) for r in rows for ws in r["audit"]["recovery"].values() for e in ws]
    for seconds in LANDMARKS:
        reasons=Counter()
        groups={}
        for seed,world,e in all_windows:
            reason,features=prefix(e,seconds)
            reasons[reason]+=1
            if features is None:continue
            outcome,ev=prior.prior.classify(e,3)
            groups.setdefault(outcome,[]).append(dict(seed=seed,world=world,**features))
        b,m=groups.get("block_first",[]),groups.get("meal_first",[])
        out[str(seconds)]=dict(selection=reasons,group_counts={k:len(v) for k,v in groups.items()},
            unique_seeds={k:len(set(r["seed"] for r in v)) for k,v in groups.items()},
            medians={k:{f:median([r[f] for r in v]) for f in ("initial_gap","last_gap","net_closing","projected_closing","closing_steps","first_closing")} for k,v in groups.items()},
            sufficient_coverage=len({r["seed"] for r in b})>=8 and len({r["seed"] for r in m})>=8,
            concordance=concordance(b,m))
    return dict(episodes=len(rows),seeds=len({r["seed"] for r in rows}),windows=len(all_windows),
        windows_by_outcome=Counter(prior.prior.classify(e,3)[0] for _,_,e in all_windows),
        skipped_overlaps=sum(r["audit"]["overlaps_skipped"] for r in rows),landmarks=out,
        behavior_changed=False,training=False,promotion=False)

def smoke():
    assert all(abs(round(t/DT)*DT-t)<1e-9 and round(t/DT)>0 for t in LANDMARKS)
    assert not set(SEEDS)&set(previous.SEEDS) and not set(WORLDS)&set(previous.WORLDS)
    p=dict(tick=0,gap=.8,actual_gap=.7,closing=.1)
    n=round(.2/DT)
    e=dict(first={},follow_ticks=n,motion_prefix=[dict(p,tick=i) for i in range(n)])
    assert prefix(e,.2)[0]=="eligible"
    assert prefix(dict(e,first={"meal":n-1}),.2)[0]=="prior_outcome"
    assert prefix(dict(e,first={"meal":n}),.2)[0]=="eligible"
    assert prefix(dict(e,follow_ticks=n-1),.2)[0]=="short_follow"
    assert prefix(dict(e,first={"contact":n-1}),.2)[0]=="prior_contact"
    assert prefix(dict(e,motion_prefix=[]),.2)[0]=="missing_geometry"
    # Same fixture as LIFE270, exact old trace after removing added motion prefix.
    a,c=observe(309209,56807,720)
    b,d=previous.observe(309209,56807,720)
    assert a==b
    fields=[r.pop("motion_prefix") for ws in c["recovery"].values() for r in ws]
    assert fields and any(x for x in fields)
    assert c==d
    print("LIFE271 landmark semantics, no leakage, exact LIFE270 trace parity passed",flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("test","run"))
    if parser.parse_args().mode=="test":return smoke()
    rows=[]
    for s,w in product(SEEDS,WORLDS):
        _,a=observe(s,w,prior.HORIZON)
        rows.append(dict(seed=s,world=w,audit=a))
    summary=summarize(rows)
    out=Path("life271-output");out.mkdir(exist_ok=True)
    for name,obj in (("summary",summary),("worlds",rows)):
        (out/(name+".json")).write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    print(json.dumps(summary),flush=True)

if __name__=="__main__":main()
