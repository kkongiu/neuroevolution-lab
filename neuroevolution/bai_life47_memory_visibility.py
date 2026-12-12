"""LIFE47: passive visibility of individual visit history in native trajectories."""
import argparse
from collections import Counter, deque
import json
import math
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from neuroevolution import bai_life41_authority as life41
from neuroevolution.bai_life46_novelty import advice, tile

sim = life41.sim
SEEDS = tuple(range(42570, 42578))
FRONT = (-1.40, -1.05, -.65, -.35, .35, .65, 1.05, 1.40)
REAR = (-2.80, -2.40, -2.00, 2.00, 2.40, 2.80)


def sector(x, y, theta, t, recent, blocked):
    points = [(x+d*math.cos(theta), y+d*math.sin(theta)) for d in (.3, .6, .9, 1.2)]
    if any(blocked(*p) for p in points):
        return "wall", None
    cells = {tile(*p) for p in points[1::2]}
    cells.discard(tile(x, y))
    if not cells:
        return "no_projected_cell", None
    return "available", mean(max(0., 24-(t-recent.get(cell, -1e20))) for cell in sorted(cells))


def legacy(args):
    x,y,heading,t,recent,blocked=args
    scores=[]
    for side in (-.65,.65):
        status, value=sector(x,y,heading+side,t,recent,blocked)
        if value is None:
            return status
        scores.append(value)
    if abs(scores[0]-scores[1])>=2:
        return "contrast"
    if not any(scores):
        return "blank_both"
    return "both_on_trace_tie" if min(scores)>0 else "weak_one_trace"


def fan(args, angles):
    x,y,h,t,r,b=args
    scores=[sector(x,y,h+a,t,r,b)[1] for a in angles]
    valid=[v for v in scores if v is not None]
    return len(valid)>=2, bool(valid and any(valid)), len(valid)>=2 and max(valid)-min(valid)>=2


def run(seed, seconds):
    native = sim.Agent
    counts=Counter()
    class Observation(native):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.recent={}
            self.past=deque()
            self.last_meals=0
            self.fed_at=0.

        def decide(self,food,snapshot,t,mode):
            super().decide(food,snapshot,t,mode)
            b=self.w.body
            if self.meals!=self.last_meals:
                self.last_meals=self.meals
                self.fed_at=t
            here=tile(b.x,b.y)
            self.recent.pop(here,None)
            self.recent[here]=t
            if len(self.recent)>256:
                self.recent.pop(next(iter(self.recent)))
            self.past.append((t,b.x,b.y,self.distance))
            while len(self.past)>1 and self.past[1][0]<=t-5+1e-8:
                self.past.popleft()
            if b.energy>65 or t-self.fed_at<5 or b.prev_collision or self.remaining:
                return
            if any((p[0]-b.x)**2+(p[1]-b.y)**2<=1.2**2 for p in food):
                return
            args=(b.x,b.y,b.heading,t,self.recent,self.w.blocked)
            k=legacy(args)
            expected={"contrast":"choice","blank_both":"no_recency_contrast",
                      "both_on_trace_tie":"no_recency_contrast","weak_one_trace":"no_recency_contrast"}
            assert advice(*args)[1]==expected.get(k,k)
            counts["eligible"]+=1
            counts["legacy_"+k]+=1
            fv,ft,fc=fan(args,FRONT)
            rv,rt,rc=fan(args,REAR)
            for name,flag in (("front_valid",fv),("front_trace",ft),("front_contrast",fc),
                              ("rear_valid",rv),("rear_trace",rt),("rear_contrast",rc)):
                counts[name]+=flag
            counts["front_added"]+=fc and k!="contrast"
            counts["front_lost"]+=k=="contrast" and not fc
            if k=="blank_both":
                counts["blank_rear_contrast"]+=rc
                _,x,y,d=self.past[0]
                counts["blank_path_lt_cell"]+=self.distance-d<.6
                counts["blank_net_lt_cell"]+=math.hypot(b.x-x,b.y-y)<.6
    with patch.object(sim,"Agent",Observation):
        watched, schedule=life41.one(seed,seconds,"native_pause",12)
    native_row,ref=life41.one(seed,seconds,"native_pause",12)
    assert watched==native_row and schedule==ref
    names=("wall","no_projected_cell","blank_both","both_on_trace_tie","weak_one_trace","contrast")
    assert counts["eligible"]==sum(counts["legacy_"+name] for name in names)
    return dict(seed=seed,seconds=seconds,counts=dict(counts), native_meals=watched["meals"],
                native_efficiency=watched["efficiency"],native_alive=watched["alive"])


def measure(rows):
    eligible=[r for r in rows if r["counts"].get("eligible",0)>=100]
    def ratio(c,n,d):
        return c.get(n,0)/c[d] if c.get(d,0) else None
    each=[]
    for r in eligible:
        c=r["counts"]
        each.append(dict(seed=r["seed"],front_net_pp=100*(c["front_added"]-c["front_lost"])/c["eligible"],
                         blank_share=ratio(c,"legacy_blank_both","eligible"),
                         rear_in_blank=ratio(c,"blank_rear_contrast","legacy_blank_both"),
                         path_lt_cell_in_blank=ratio(c,"blank_path_lt_cell","legacy_blank_both")))
    return dict(adequate_worlds=len(each), worlds=each,
                blank_dominates=sum(x["blank_share"]>=.5 for x in each)>=6,
                front_candidate=sum(x["front_net_pp"]>=15 for x in each)>=6,
                rear_present=sum((x["rear_in_blank"] or 0)>=.20 for x in each)>=6,
                mostly_low_path=sum((x["path_lt_cell_in_blank"] or 0)>=.5 for x in each)>=6)


def self_test():
    x,y,t=6.3,6.3,10.
    clear=lambda x,y:False
    left={tile(x+1.2*math.cos(.65), y-1.2*math.sin(.65)):t}
    assert legacy((x,y,0,t,{},clear))=="blank_both"
    assert legacy((x,y,0,t,left,clear))=="contrast"
    assert fan((x,y,0,t,left,clear),FRONT)[2]
    assert legacy((x,y,0,t,left,lambda x,y:y>6.5))=="wall"
    fixture=[dict(seed=i,counts=dict(eligible=100,front_added=17,front_lost=2,
                                   legacy_blank_both=51,blank_rear_contrast=11,
                                   blank_path_lt_cell=26)) for i in range(6)]
    assert measure(fixture)["front_candidate"] and measure(fixture)["rear_present"]
    assert not measure(fixture[:-1])["front_candidate"]


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    self_test()
    rows=[run(s,45 if args.smoke else 240) for s in ((42569,) if args.smoke else SEEDS)]
    out=dict(by_world=rows,decision=measure(rows))
    print("BAI_LIFE47_"+("SMOKE" if args.smoke else "SUMMARY")+" "+json.dumps(out,allow_nan=False),flush=True)
    args.out.write_text(json.dumps(out,allow_nan=False))
