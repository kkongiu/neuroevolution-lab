"""LIFE48: use the last exit direction on a true revisit, not ahead-of-body scent."""
import argparse
import json
import math
import random
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from neuroevolution import bai_life41_authority as life41
from neuroevolution.bai_life46_novelty import tile

sim=life41.sim
SEEDS=tuple(range(42580,42588))
ARMS=("native","sham","route_memory")


class ExitLedger:
    def __init__(self):
        self.home=None
        self.last_xy=None
        self.serial=0
        self.exits={}

    def observe(self,x,y,t):
        cell=tile(x,y)
        prev_xy=self.last_xy
        self.last_xy=(x,y)
        if self.home is None:
            self.home=cell
        if cell==self.home:
            return None
        self.serial+=1
        self.exits.pop(self.home,None)
        self.exits[self.home]=(t,self.serial,math.atan2(y-prev_xy[1],x-prev_xy[0]))
        if len(self.exits)>256:
            self.exits.pop(next(iter(self.exits)))
        self.home=cell
        old=self.exits.get(cell)
        if old is not None and 3<=t-old[0]<=24 and self.serial-old[1]>=3:
            return old[2]
        return None


def corridor(x,y,theta,blocked):
    return not any(blocked(x+d*math.cos(theta),y+d*math.sin(theta))
                   for d in (.3,.6,.9,1.2))


def route_advice(x,y,heading,earlier_exit,blocked):
    left,right=heading-.9,heading+.9
    if not (corridor(x,y,left,blocked) and corridor(x,y,right,blocked)):
        return 0, "wall"
    diff=math.cos(left-earlier_exit)-math.cos(right-earlier_exit)
    return (0,"tie") if abs(diff)<.25 else (1 if diff>0 else -1,"choice")


def route_sign(*args):
    return route_advice(*args)[0]


def self_test():
    h=ExitLedger()
    assert h.observe(.3,.3,0) is None
    assert h.observe(.9,.3,1) is None
    assert h.observe(.9,.9,2) is None
    assert h.observe(.3,.9,3) is None
    assert h.observe(.3,.3,4)==0.
    assert h.observe(.9,.3,4.2) is None
    h=ExitLedger()
    for x,y,t in [(.3,.3,0),(.9,.3,1),(.9,.9,2),(.3,.9,3)]:
        h.observe(x,y,t)
    assert h.observe(.3,.3,26) is None
    no_wall=lambda x,y:False
    assert route_sign(6,6,0,-.8,no_wall)==1
    assert route_sign(6,6,0,.8,no_wall)==-1
    assert route_sign(6,6,0,0,no_wall)==0
    assert route_sign(6,6,0,.8,lambda x,y:y>6.2)==0


def run(seed, seconds, arm):
    root_agent = sim.Agent

    class Search(root_agent):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            ident=int(self.individual.individual_id.split("-")[-1])
            self.rng=random.Random((seed+1)*84061+ident*193)
            self.history=ExitLedger()
            self.hold_after=0.
            self.next_route=0.
            self.sign=0
            self.explore_requested=False
            self.old_meals=0
            self.fed_at=0.

        def decide(self,food,snapshot,t,mode):
            super().decide(food,snapshot,t,mode)
            self.explore_requested=False
            b=self.w.body
            entry=self.history.observe(b.x,b.y,t)
            if self.meals!=self.old_meals:
                self.old_meals=self.meals
                self.fed_at=t
            if (b.energy>65 or t-self.fed_at<5 or b.prev_collision or self.remaining
                or any((p[0]-b.x)**2+(p[1]-b.y)**2<=1.2**2 for p in food)):
                self.hold_after=t
                return
            self.audit["search_no_food"]+=1
            if t>=self.hold_after-1e-8:
                self.sign=0
                if entry is None:
                    return
                self.audit["route_reentry"]+=1
                if t<self.next_route-1e-8:
                    self.audit["route_cooldown"]+=1
                    return
                side,reason=route_advice(b.x,b.y,b.heading,entry,self.w.blocked)
                if side==0:
                    self.audit["route_"+reason]+=1
                    return
                self.audit["search_eligible"]+=1
                self.next_route=t+5
                if arm=="native":
                    return
                self.sign=side if arm=="route_memory" else self.rng.choice((-1,1))
                self.hold_after=t+.6
            # Recheck the selected corridor at each scheduled decision.
            if not self.sign or not corridor(b.x,b.y,b.heading+self.sign*.9,self.w.blocked):
                self.hold_after=t
                self.audit["route_abort_corridor"]+=1
                return
            speed,turn=self.baseline
            requested=max(-1.,min(1.,turn+.45*self.sign))
            self.baseline=(speed,requested)
            self.explore_requested=abs(requested-turn)>1e-12
            self.cognitive=self.explore_requested

        def move_at(self, t, **kwargs):
            eligible = self.explore_requested and not self.w.body.prev_collision and not self.last_wall
            result = super().move_at(t, **kwargs)
            if eligible and not self.active:
                self.audit["search_applied"] += 1
            return result

    with patch.object(sim, "Agent", Search):
        row, schedule = life41.one(seed, seconds, "native_pause", 12)
    row["arm"] = arm
    for key in ("search_no_food", "search_eligible", "search_applied", "wall_collisions",
                "route_reentry", "route_cooldown", "route_wall", "route_tie", "route_abort_corridor"):
        row[key] = sum(d[key] if key in d else d["audit"].get(key, 0) for d in row["details"])
    return row, schedule


def compare(worlds):
    exposed = [w for w in worlds if min(r["search_applied"] for r in w["rows"][1:]) >= 80]
    pairs = []
    for world in exposed:
        base, sham, memory = world["rows"]
        pairs.append(dict(
            seed=world["seed"],
            advantage=[memory["efficiency"]/a["efficiency"]-1 if a["efficiency"] else None
                       for a in (base, sham)],
            coverage_delta=memory["visited_per_founder"] - sham["visited_per_founder"],
            safety=dict(survivors=memory["alive"] >= base["alive"],
                        energy_cost=memory["cost"] <= base["cost"]*1.05,
                        contacts=memory["contacts"] <= base["contacts"]*1.10,
                        walls=memory["wall_collisions"] <= base["wall_collisions"]*1.10)))
    gains = [p["advantage"] for p in pairs]
    means = [mean(g[i] for g in gains) if gains and all(g[i] is not None for g in gains)
             else None for i in range(2)]
    wins = sum(all(g is not None and g > 0 for g in p["advantage"]) for p in pairs)
    safety = all(all(p["safety"].values()) for p in pairs)
    passed = (len(pairs) >= 6 and all(g is not None and g >= .05 for g in means)
              and wins >= 6 and safety)
    return dict(pairs=pairs, exposed=len(pairs), mean_efficiency_gain=means,
                wins_against_both=wins, safety_all_exposed=safety, diagnostic_pass=passed)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    self_test()
    worlds = []
    for seed in (42579,) if args.smoke else SEEDS:
        cases = [run(seed, 150 if args.smoke else 240, arm) for arm in ARMS]
        rows = [r for r, _ in cases]
        assert all(s == cases[0][1] for _, s in cases)
        assert all([d["initial"] for d in r["details"]] ==
                   [d["initial"] for d in rows[0]["details"]] for r in rows)
        ref, ref_schedule = life41.one(seed, 150 if args.smoke else 240, "native_pause", 12)
        assert ref_schedule == cases[0][1]
        assert all(rows[0][k] == ref[k] for k in ("records","meals","gain","cost","contacts","alive"))
        assert rows[0]["search_applied"] == 0
        worlds.append(dict(seed=seed, rows=rows))
    outcome = compare(worlds)
    compact = [{k: v for k, v in r.items() if k not in ("records", "details")}
               for w in worlds for r in w["rows"]]
    print("BAI_LIFE48_" + ("SMOKE" if args.smoke else "SUMMARY") + " " +
          json.dumps(dict(outcome=outcome, per_world=compact), allow_nan=False), flush=True)
    args.out.write_text(json.dumps(dict(outcome=outcome, worlds=worlds), allow_nan=False))
