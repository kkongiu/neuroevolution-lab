"""LIFE268: passive return to odor and first meal after a contact gate clears."""
import argparse
from collections import Counter, defaultdict
from itertools import product
import json
import math
from pathlib import Path
import statistics
from unittest.mock import patch

from neuroevolution import bai_life267_contact_bouts as prior

SEEDS = range(308200,308216)
WORLDS = (56713,56741,56759)
HORIZON = 720
WINDOWS = (3,10)
DT = prior.DT
MAX_TICKS = round(WINDOWS[-1]/DT)


class Recovery(prior.Tracker):
    def __init__(self):
        super().__init__()
        self.events = defaultdict(list)
        self.active = {}
        self.last = {}
        self.skipped = 0

    def current(self,key,tick):
        r = self.active.get(key)
        return r if r is not None and 0 <= tick-r["start"] < MAX_TICKS else None

    def note(self,key,tick,event):
        r = self.current(key,tick)
        if r is not None:
            r["first"].setdefault(event,tick-r["start"])

    def physical(self,key,tick,wall,peer):
        super().physical(key,tick,wall,peer)
        self.last[key] = tick
        if wall or peer:
            self.note(key,tick,"contact")
        if peer:
            self.note(key,tick,"peer")

    def decision(self,key,tick,energy,position,food,collision,thermal):
        g = self.gate_open.get(key)
        super().decision(key,tick,energy,position,food,collision,thermal)
        if g is None or g.get("clear_tick") != tick or not (g["near_food_at_clear"] and g["low_at_clear"]):
            return
        if self.current(key,tick) is not None:
            self.skipped += 1
            return
        r = dict(start=tick,energy=energy,gate_decisions=g["n"],first={},low_meals=0,all_meals=0)
        self.events[key].append(r)
        self.active[key] = r

    def results(self):
        for key,events in self.events.items():
            for e in events:
                e["follow_ticks"] = max(0,min(MAX_TICKS,self.last.get(key,e["start"]-1)-e["start"]+1))
        return dict(super().results(),recovery=dict(self.events),overlaps_skipped=self.skipped)


def observe(seed,world,seconds):
    sim,base = prior.parent.SIM,prior.parent.prior.BASE_AGENT
    actual_decide,actual_sense,actual_feed = base.decide,prior.parent.sensor_state,sim.feed
    log = Recovery()
    time = {}
    meals = Counter()

    def before_decide(a,food,snapshot,t,mode):
        k = a.individual.individual_id
        tick = round(t/DT)
        time[k] = tick
        if a.w.body.prev_collision:
            log.note(k,tick,"blocked_again")
        return actual_decide(a,food,snapshot,t,mode)

    def sensor(a):
        state = actual_sense(a)
        k = a.individual.individual_id
        if state is not None:
            log.note(k,time[k],"direction")
        return state

    def feed(agents,food,t):
        tick = round(t/DT)
        before = {a.individual.individual_id:(a.meals,a.w.body.energy) for a in agents}
        for a in agents:
            k = a.individual.individual_id
            if log.current(k,tick) is not None:
                b = a.w.body
                if not any(math.dist((b.x,b.y),p)<=prior.prior.RADIUS for p in set(food)):
                    log.note(k,tick,"no_food_near_before_feed")
        result = actual_feed(agents,food,t)
        for a in agents:
            k = a.individual.individual_id
            n,e = before[k]
            if a.meals != n:
                assert a.meals == n+1
                meals[k] += 1
                r = log.current(k,tick)
                if r is not None:
                    r["all_meals"] += 1
                    log.note(k,tick,"meal")
                    if e < prior.prior.THRESHOLD:
                        r["low_meals"] += 1
                        log.note(k,tick,"low_meal")
        return result

    # These nested read-only hooks retain LIFE267's source and recovery attribution.
    with patch.object(prior,"Tracker",return_value=log),patch.object(base,"decide",before_decide),          patch.object(prior.parent,"sensor_state",sensor),patch.object(sim,"feed",feed):
        raw,audit = prior.observe(seed,world,seconds)
    for r in raw["records"]:
        assert meals[r["id"]] == r["meals"]
    qualifying = sum(x.get("exit") == "clear" and x["near_food_at_clear"] and x["low_at_clear"]
                     for runs in audit["gate"].values() for x in runs)
    assert qualifying == sum(map(len,audit["recovery"].values())) + audit["overlaps_skipped"]
    return raw,audit


def classify(e,seconds):
    limit = round(seconds/DT)
    ev = {k:v for k,v in e["first"].items() if v < limit}
    meal,block = ev.get("meal"),ev.get("blocked_again")
    if meal is None and block is None:
        result = "neither" if e["follow_ticks"]>=limit else "censored_before_either"
    elif meal is None or block is not None and block<=meal:
        # A policy decision precedes the feed phase within the same simulation tick.
        result = "block_first"
    else:
        result = "meal_first"
    return result,ev


def summarize(rows,seconds):
    counts, lat = Counter(),defaultdict(list)
    for r in rows:
        for windows in r["audit"]["recovery"].values():
            for e in windows:
                group,ev = classify(e,seconds)
                counts[group] += 1
                for name,tick in ev.items():
                    counts["any_"+name] += 1
                    lat[name].append(tick*DT)
                if e["follow_ticks"]<round(seconds/DT):
                    counts["incomplete_follow_up"] += 1
    return dict(counts=counts,event_latency_median_seconds={name:statistics.median(v) for name,v in sorted(lat.items())})


def smoke():
    assert classify(dict(first={"meal":3,"blocked_again":3},follow_ticks=5),3)[0]=="block_first"
    assert classify(dict(first={"meal":3,"blocked_again":6},follow_ticks=9),3)[0]=="meal_first"
    assert classify(dict(first={},follow_ticks=5),3)[0]=="censored_before_either"
    assert classify(dict(first={"meal":round(3/DT)},follow_ticks=MAX_TICKS),3)[0]=="neither"
    log = Recovery()
    log.physical("a",3,False,True)
    log.decision("a",4,39.,(0.,0.),[(1.,0.)],True,False)
    log.decision("a",8,39.,(0.,0.),[(1.,0.)],False,False)
    log.note("a",8,"direction")
    log.physical("a",9,False,True)
    log.note("a",10,"meal")
    assert log.results()["recovery"]["a"][0]["first"] == {"direction":0,"contact":1,"peer":1,"meal":2}
    for s,w,threshold in zip((308090,308091),WORLDS,(40.,91.)):
        with patch.object(prior.prior,"THRESHOLD",threshold):
            a,c = observe(s,w,40)
        assert a == prior.parent.trial(s,w,"local",40), "Passive recorder changed policy"
    assert not set(SEEDS)&set(prior.SEEDS) and not set(WORLDS)&set(prior.WORLDS)
    print("LIFE268 eligibility, tie ordering, censoring and unchanged replay passed",flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("test","run"))
    if p.parse_args().mode == "test":
        return smoke()
    rows = []
    for s,w in product(SEEDS,WORLDS):
        r,a = observe(s,w,HORIZON)
        rows.append(dict(seed=s,world=w,audit=a,alive=r["alive"],energy=r["energy"]))
    summary = dict(episodes=len(rows),seeds=len(SEEDS),seeds_with_recovery=len({
        r["seed"] for r in rows if any(r["audit"]["recovery"].values())}),
        windows=sum(len(v) for r in rows for v in r["audit"]["recovery"].values()),
        skipped_overlaps=sum(r["audit"]["overlaps_skipped"] for r in rows),
        clocks={t:summarize(rows,t) for t in WINDOWS},training=False,promotion=False)
    out=Path("life268-output")
    out.mkdir(exist_ok=True)
    for name,obj in (("summary",summary),("worlds",rows)):
        (out/(name+".json")).write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    main()
