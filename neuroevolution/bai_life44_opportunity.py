"""LIFE44: reserve-stratified replay with baseline food availability tracked."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import median
from unittest.mock import patch

from neuroevolution import bai_life41_authority as life41
from neuroevolution import bai_life43_stages as life43

sim = life41.sim
SEEDS = tuple(range(42540, 42546))
WINDOWS = (4, 12)


def energy_band(energy):
    return "hungry" if energy <= 50. else "medium" if energy < 70. else "high"


def experiment(seed, seconds):
    native = sim.Agent
    native_feed = sim.feed
    rows, pending = [], []
    counts = Counter()

    def feed(agents, food, t):
        if pending:
            inventory = Counter(food)
            follow = []
            for row, target in pending:
                row["before_feed"].append(inventory[target])
                if len(row["before_feed"]) < 12:
                    follow.append((row,target))
            pending[:] = follow
        return native_feed(agents, food, t)

    class Instrumented(native):
        def decide(self, food, snapshot, t, mode):
            super().decide(food, snapshot, t, mode)
            self.probe = None
            b = self.w.body
            if b.energy >= 90. or b.prev_collision or self.remaining:
                return
            band=energy_band(b.energy)
            counts[band+"/decisions"] += 1
            if not food:
                return
            target=min(food,key=lambda p:(math.dist((b.x,b.y),p),p[0],p[1]))
            gap=math.dist((b.x,b.y),target)
            if not .55 < gap <= 1.2:
                return
            error=life43.life42.angle(math.atan2(target[1]-b.y,target[0]-b.x)-b.heading)
            if abs(error) >= .10:
                self.probe=(target,gap,error,t,band)

        def move_at(self,t,**kwargs):
            probe=getattr(self,"probe",None)
            self.probe=None
            if not probe or probe[3]!=t or self.active or self.last_wall:
                return super().move_at(t,**kwargs)
            target,gap,error,_,band=probe
            body=self.w.body
            sign=1 if error>0 else -1
            options=[life43.replay_case(self,t,target,d,native.move_at) for d in (0,sign)]
            r=dict(id=self.individual.individual_id,t=t,energy=body.energy,band=band,distance=gap,
                   speed=body.speed,before_feed=[], native_gap=[s["gap"] for s in options[0]],
                   toward_gap=[s["gap"] for s in options[1]])
            st=super().move_at(t,**kwargs)
            n=options[0][0]
            assert max(abs(getattr(body,k)-n[k]) for k in ("x","y","heading"))<1e-10
            counts[band+"/samples"]+=1
            rows.append(r); pending.append((r,target))
            return st

    with patch.object(sim,"Agent",Instrumented), patch.object(sim,"feed",feed):
        observed,schedule=life41.one(seed,seconds,"native_pause",12)
    control,reference=life41.one(seed,seconds,"native_pause",12)
    assert schedule==reference and observed==control
    assert rows and all(len(r["before_feed"])>=1 for r in rows)

    return dict(seed=seed,seconds=seconds,counts=dict(counts),rows=rows)


def measures(world):
    per_band={}
    for band in ("hungry","medium","high"):
        rs=[x for x in world["rows"] if x["band"]==band]
        stats=dict(decisions=world["counts"].get(band+"/decisions",0),sampled=len(rs),
                   median_start_speed=median(r["speed"] for r in rs) if rs else None,windows={})
        for window in WINDOWS:
            avail=[r for r in rs if len(r["before_feed"])>=window]
            def reaches(rec,arm):
                return any(q>0 and d<=.55 for q,d in zip(rec["before_feed"][:window],rec[arm+"_gap"][:window]))
            k=len(avail)
            stats["windows"][str(window)]=dict(
                complete=k,resource_survives=sum(x["before_feed"][window-1]>0 for x in avail),
                native=sum(reaches(r,"native") for r in avail),
                toward=sum(reaches(r,"toward") for r in avail),
                added=sum(reaches(r,"toward") and not reaches(r,"native") for r in avail),
                lost=sum(reaches(r,"native") and not reaches(r,"toward") for r in avail))
        per_band[band]=stats
    return dict(seed=world["seed"],bands=per_band)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    worlds=[experiment(42539,30)] if a.smoke else [experiment(s,240) for s in SEEDS]
    results=[measures(w) for w in worlds]
    print("BAI_LIFE44_"+("SMOKE" if a.smoke else "SUMMARY")+" "+json.dumps(results),flush=True)
    a.out.write_text(json.dumps(dict(per_seed=results,worlds=worlds),separators=(",",":"),allow_nan=False))
