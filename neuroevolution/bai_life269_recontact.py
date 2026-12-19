"""LIFE269: passive peer geometry and physical recontact following odor-gate clearance."""
import argparse
from collections import Counter
from itertools import product
import json
import math
from pathlib import Path
from statistics import median
from unittest.mock import patch

from neuroevolution import bai_life268_post_contact as prior

SEEDS = range(309200,309224)
WORLDS = (56807,56821,56843)
HORIZON = 720
DT = prior.DT
SPAN = round(3/DT)
NEAR_PEER = 1.0

def geometry(key,snapshot,food):
    p = next(a.position for a in snapshot if a.id==key)
    others = [a for a in snapshot if a.id!=key]
    assert len(others)<=1
    if not others:
        return dict(peer=None,peer_gap=None,shared_nearest=None)
    other=others[0]
    sites=set(food)
    def nearest(pos):
        return min(sites,key=lambda q:(math.dist(pos,q),q),default=None)
    one,two=nearest(p),nearest(other.position)
    shared=(one==two and math.dist(p,one)<=prior.prior.prior.RADIUS
            and math.dist(other.position,two)<=prior.prior.prior.RADIUS) if one is not None else False
    return dict(peer=other.id,peer_gap=math.dist(p,other.position),shared_nearest=shared)

class Audit(prior.Recovery):
    def __init__(self):
        super().__init__()
        self.context={}
        self.peer_contact={}

    def decision(self,k,tick,energy,position,food,collision,thermal):
        super().decision(k,tick,energy,position,food,collision,thermal)
        r=self.current(k,tick)
        if r is not None and r["start"]==tick:
            seen,geo=self.context[k]
            assert seen==tick
            r["at_clear"]=geo
            r["last_peer_contact_before_clear"]=(
                tick-self.peer_contact[k] if k in self.peer_contact else None)
            r["first_peer_contact_geometry"]=None
            r["contacts_by_tick"]=[]

    def physical(self,k,tick,wall,peer):
        r=self.current(k,tick)
        if peer:
            self.peer_contact[k]=tick
            if r is not None and tick-r["start"]<SPAN:
                r["contacts_by_tick"].append(tick-r["start"])
        super().physical(k,tick,wall,peer)

def observe(seed,world,horizon):
    log=Audit()
    sim,base=prior.prior.parent.SIM,prior.prior.parent.prior.BASE_AGENT
    decide0,separate0,move0=base.decide,sim.separate,base.move_at
    tick_of_move=None

    def move(a,t,**kwargs):
        nonlocal tick_of_move
        tick_of_move=round(t/DT)
        return move0(a,t,**kwargs)

    def decide(a,food,snapshot,t,mode):
        k=a.individual.individual_id
        if k in log.gate_open and not a.w.body.prev_collision:
            log.context[k]=(round(t/DT),geometry(k,snapshot,food))
        return decide0(a,food,snapshot,t,mode)

    def separate(agents,old,collision_pairs=None):
        positions={a.individual.individual_id:(a.w.body.x,a.w.body.y) for a in agents}
        hit=separate0(agents,old,collision_pairs)
        for k in hit:
            r=log.current(k,tick_of_move)
            if r is None or r["first_peer_contact_geometry"] is not None:
                continue
            other=r["at_clear"]["peer"]
            assert other in hit, "Two-peer scenario has a unique other founder"
            r["first_peer_contact_geometry"]=dict(
                tick=tick_of_move-r["start"], prior_gap=math.dist(old[k],old[other]),
                proposed_gap=math.dist(positions[k],positions[other]))
        return hit

    with patch.object(prior,"Recovery",return_value=log),patch.object(base,"decide",decide),patch.object(base,"move_at",move),patch.object(sim,"separate",separate):
        raw,audit=prior.observe(seed,world,horizon)
    for windows in audit["recovery"].values():
        for r in windows:
            g=r["first_peer_contact_geometry"]
            assert (None if g is None else g["tick"])==r["first"].get("peer")
    return raw,audit

def summarize(rows):
    results=[]
    for row in rows:
        for windows in row["audit"]["recovery"].values():
            for e in windows:
                result,ev=prior.classify(e,3)
                geo=e["at_clear"]
                gap=geo["peer_gap"]
                contacts=e["contacts_by_tick"]
                n_bouts=sum(j==0 or contacts[j-1]+1!=t for j,t in enumerate(contacts))
                results.append(dict(seed=row["seed"],result=result,events=ev,peer_gap=gap,
                    close=gap is not None and gap<=NEAR_PEER,shared=geo["shared_nearest"],bouts=n_bouts,
                    prior_peer_lag=e["last_peer_contact_before_clear"],follow_complete=e["follow_ticks"]>=SPAN))
    blocks = [r for r in results if r["result"]=="block_first"]
    med=lambda values:median(values) if values else None
    groups={}
    for name in sorted({r["result"] for r in results}):
        rr=[r for r in results if r["result"]==name]
        groups[name]=dict(windows=len(rr),seeds=len({r["seed"] for r in rr}),peer_within_1=sum(r["close"] for r in rr),
            shared_nearest=sum(r["shared"] is True for r in rr),peer_gap_median=med([r["peer_gap"] for r in rr if r["peer_gap"] is not None]),
            peer_recontact=sum("peer" in r["events"] for r in rr),multi_peer_bout=sum(r["bouts"]>1 for r in rr),
            incomplete=sum(not r["follow_complete"] for r in rr))
    leads=[(r["events"]["blocked_again"]-r["events"]["peer"])*DT for r in blocks
           if r["events"].get("peer",math.inf)<r["events"]["blocked_again"]]
    return dict(episodes=len(rows),seeds=len({r["seed"] for r in rows}),windows=len(results),
                seeds_with_windows=len({r["seed"] for r in results}),groups=groups,
                block_first_with_preceding_peer=len(leads),peer_to_block_median_seconds=med(leads),
                skipped_overlaps=sum(r["audit"]["overlaps_skipped"] for r in rows),
                behavior_changed=False,training=False,promotion=False)

def smoke():
    prior.smoke()
    params=((309090,WORLDS[0],40.),(309091,WORLDS[1],91.))
    for s,w,threshold in params:
        with patch.object(prior.prior.prior,"THRESHOLD",threshold):
            a,c=observe(s,w,40)
            b,d=prior.observe(s,w,40)
        assert a==b
        hide={"at_clear","last_peer_contact_before_clear","first_peer_contact_geometry","contacts_by_tick"}
        for windows in c["recovery"].values():
            for e in windows:
                for k in hide:
                    del e[k]
        assert c==d, "LIFE269 changed LIFE268's event ledger"
    from types import SimpleNamespace
    actors=[SimpleNamespace(id='a',position=(0.,0.)),SimpleNamespace(id='b',position=(.7,0.))]
    assert geometry('a',actors,[(.3,0.)]) == dict(peer='b',peer_gap=.7,shared_nearest=True)
    assert geometry('a',actors,[(0.,0.),(.7,0.)])["shared_nearest"] is False
    assert geometry('a',actors[:1],[(0.,0.)])["peer_gap"] is None
    assert not set(SEEDS)&set(prior.SEEDS) and not set(WORLDS)&set(prior.WORLDS)
    print("LIFE269 unchanged trajectories and LIFE268 ledger, geometry and seed isolation passed",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("test","run"))
    if p.parse_args().mode=="test":
        return smoke()
    rows=[]
    for s,w in product(SEEDS,WORLDS):
        r,a=observe(s,w,HORIZON)
        rows.append(dict(seed=s,world=w,audit=a,alive=r["alive"],energy=r["energy"]))
    summary=summarize(rows)
    out=Path("life269-output")
    out.mkdir(exist_ok=True)
    for name,obj in (("summary",summary),("worlds",rows)):
        (out/(name+".json")).write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    print(json.dumps(summary),flush=True)

if __name__=="__main__":
    main()
