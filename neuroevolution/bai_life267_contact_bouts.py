"""LIFE267: read-only contact bout and odor-gate recovery audit."""
import argparse
from collections import Counter, defaultdict
from itertools import product
import json
import math
from pathlib import Path
import statistics
from unittest.mock import patch

from neuroevolution import bai_life263_local_student as parent
from neuroevolution import bai_life265_low_opportunities as prior

SEEDS = range(307200,307212)
WORLDS = (56617,56651)
SECONDS = 720
DT = parent.SIM.DT
DECISION_TICKS = round(prior.DECISION_STEP/DT)
LONG = 1.0

def source(wall,peer):
    return "both" if wall and peer else "wall" if wall else "peer" if peer else None


class Tracker:
    def __init__(self):
        self.body_runs = defaultdict(list)
        self.body_open = {}
        self.gate_runs = defaultdict(list)
        self.gate_open = {}
        self.counts = Counter()

    def physical(self,key,tick,wall,peer):
        kind = source(wall,peer)
        if kind is None:
            self.body_open.pop(key,None)
            return
        self.counts["wall_events"] += int(wall)
        self.counts["peer_events"] += int(peer)
        active = self.body_open.get(key)
        if active is None or tick-active["last"] != 1:
            active = dict(start=tick,last=tick,onset=kind,source_ticks=Counter(),linked_low_near=0)
            self.body_runs[key].append(active)
            self.body_open[key] = active
        active["last"] = tick
        active["source_ticks"][kind] += 1

    def decision(self,key,tick,energy,position,food,collision,thermal):
        near = [(math.dist(position,p),p) for p in set(food)]
        dist,point = min(near,default=(math.inf,None))
        relevant = energy < prior.THRESHOLD and dist <= prior.RADIUS
        g = self.gate_open.get(key)
        if g is not None and tick-g["last"] != DECISION_TICKS:
            g["exit"] = "missing_next_decision"
            self.gate_open.pop(key)
            g = None
        if not collision and not thermal:
            if g is not None:
                self.gate_open.pop(key)
                g.update(exit="clear",clear_tick=tick,near_food_at_clear=dist<=prior.RADIUS,
                         low_at_clear=energy<prior.THRESHOLD,
                         same_site_present_at_clear=tuple(g["site"]) in food,
                         same_site_near_at_clear=tuple(g["site"]) in food and math.dist(position,g["site"])<=prior.RADIUS)
            if relevant:
                self.counts["clear_low_near"] += 1
            return
        if relevant:
            self.counts["collision_low_near" if collision else "thermal_low_near"] += 1
        b = self.body_open.get(key) if collision else None
        if b is not None and b["last"] != tick-1:
            b = None
        if g is None:
            if not (collision and relevant):
                return
            g = dict(start=tick,last=tick,site=point,exit="end_or_death",
                     start_source=b["onset"] if b else "unresolved",relevant_blocked=0,
                     sources=Counter(),physical_bout_starts=set(),n=0)
            self.gate_runs[key].append(g)
            self.gate_open[key] = g
        g["last"] = tick
        g["n"] += 1
        g["sources"][b["onset"] if b else "unresolved" if collision else "thermal"] += 1
        if collision and relevant:
            g["relevant_blocked"] += 1
            if b is not None:
                b["linked_low_near"] += 1
                g["physical_bout_starts"].add(b["start"])
            else:
                self.counts["unresolved_collision_low_near"] += 1

    def results(self):
        for runs in self.gate_runs.values():
            for r in runs:
                r["physical_bout_starts"] = sorted(r["physical_bout_starts"])
        return dict(counts=self.counts,physical=self.body_runs,gate=self.gate_runs)


def observe(seed,world,seconds):
    sim,base = parent.SIM,parent.prior.BASE_AGENT
    original_move,original_separate,original_decide = base.move_at,sim.separate,base.decide
    pending,tracker = {},Tracker()

    def move(a,t,**kwargs):
        result = original_move(a,t,**kwargs)
        k = a.individual.individual_id
        assert k not in pending
        pending[k] = (round(t/DT),bool(result["collision"]))
        return result

    def separate(agents,old,collision_pairs=None):
        hits = original_separate(agents,old,collision_pairs)
        for a in agents:
            k = a.individual.individual_id
            tick,wall = pending.pop(k)
            tracker.physical(k,tick,wall,k in hits)
        assert not pending
        return hits

    def decide(a,food,snapshot,t,mode):
        result = original_decide(a,food,snapshot,t,mode)
        b,k = a.w.body,a.individual.individual_id
        if b.energy < prior.THRESHOLD or k in tracker.gate_open:
            therm = False
            if not b.prev_collision:
                tmp,ss = sim.aq.c.thermal_sense(a.w,1.)
                therm = sim.aq.c.protect(a.baseline,tmp,ss,"priority")[1] > 0
            tracker.decision(k,round(t/DT),b.energy,(b.x,b.y),food,bool(b.prev_collision),therm)
        return result

    with patch.object(base,"move_at",move), patch.object(sim,"separate",separate), patch.object(base,"decide",decide):
        raw = parent.trial(seed,world,"local",seconds)
    assert tracker.counts["peer_events"] == raw["contacts"]
    assert sum(r["relevant_blocked"] for a in tracker.gate_runs.values() for r in a) == tracker.counts["collision_low_near"]
    return raw,tracker.results()


def smoke():
    u = Tracker()
    u.physical("a",3,False,True)
    u.decision("a",4,39.,(0.,0.),[(1.,0.)],True,False)
    u.physical("a",4,True,True)
    u.physical("a",5,False,False)
    u.physical("a",7,True,False)
    u.decision("a",8,39.,(0.,0.),[(1.,0.)],True,False)
    u.decision("a",12,39.,(0.,0.),[(2.,0.)],False,False)
    r = u.results()
    assert [b["onset"] for b in r["physical"]["a"]] == ["peer","wall"]
    g = r["gate"]["a"][0]
    assert g["n"] == 2 and g["exit"] == "clear" and g["physical_bout_starts"] == [3,7]
    assert not g["near_food_at_clear"] and not g["same_site_near_at_clear"]
    for s,w,threshold in zip((307090,307091),WORLDS,(40.,91.)):
        with patch.object(prior,"THRESHOLD",threshold):
            a,c = observe(s,w,40)
        assert a == parent.trial(s,w,"local",40), "Passive recorder changed policy"
    print("LIFE267 physical source, repeated gate, food-at-clear and unchanged replay passed",flush=True)


def summarize(rows):
    counts, onset, run_start, exits = Counter(), Counter(), Counter(), Counter()
    physical, gate = [], []
    for r in rows:
        counts.update(r["audit"]["counts"])
        for ls in r["audit"]["physical"].values():
            physical.extend(x for x in ls if x["linked_low_near"])
        for ls in r["audit"]["gate"].values():
            gate.extend(ls)
    for bout in physical:
        onset[bout["onset"]] += bout["linked_low_near"]
    for g in gate:
        run_start[g["start_source"]] += 1
        exits[g["exit"]] += 1
    dt_dec = DT*DECISION_TICKS
    lengths = [g["n"]*dt_dec for g in gate]
    long_runs = [g for g in gate if g["n"]*dt_dec>=LONG-1e-8]
    eligible = [g for g in gate if g["exit"]=="clear"]
    return dict(episodes=len(rows),seeds=len({r["seed"] for r in rows}),counts=counts,
                linked_physical_bouts=len(physical),physical_origin_blocked_decisions=onset,
                gate_bouts=len(gate),gate_start_source=run_start,gate_exits=exits,
                long_gate_bouts=len(long_runs),blocked_decisions_in_long_gate_bouts=sum(g["relevant_blocked"] for g in long_runs),
                duration_median_s=statistics.median(lengths) if lengths else None,duration_max_s=max(lengths,default=None),
                cleared_count=len(eligible),same_site_still_near=sum(g["same_site_near_at_clear"] for g in eligible),
                any_food_still_near=sum(g["near_food_at_clear"] for g in eligible),
                low_at_clear=sum(g["low_at_clear"] for g in eligible),
                cleared_low_with_food_near=sum(g["low_at_clear"] and g["near_food_at_clear"] for g in eligible),
                long_cutoff_seconds=LONG,training=False,promotion=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("test","run"))
    if p.parse_args().mode == "test":
        return smoke()
    rows = []
    for s,w in product(SEEDS,WORLDS):
        r,a = observe(s,w,SECONDS)
        rows.append(dict(seed=s,world=w,audit=a,alive=r["alive"],energy=r["energy"]))
    summary=summarize(rows)
    out=Path("life267-output")
    out.mkdir(exist_ok=True)
    for name,obj in (("summary",summary),("worlds",rows)):
        (out/(name+".json")).write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    main()
