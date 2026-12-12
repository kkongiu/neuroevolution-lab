"""LIFE50: isolate temporal structure of randomized food from its spatial marginal."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
from statistics import mean
from unittest.mock import patch

from neuroevolution import bai_life41_authority as life41
from neuroevolution import bai_life49_food_memory as life49

sim = life41.sim
SEEDS = tuple(range(42620, 42628))
POSITION = sim.random_birth_position


def schedules(seed, n, blocked):
    rng = random.Random(seed*89317+99991)
    centers, points = [], []
    for i in range(n):
        if i % 40 == 0:
            for _ in range(1000):
                p = POSITION(rng, blocked, (), tries=100)
                if p is not None and all(math.dist(p,c)>=6 for c in centers):
                    centers.append(p)
                    break
            else:
                raise RuntimeError("no separated region")
        if i % 5 == 4:
            p = POSITION(rng, blocked, (), tries=100)
        else:
            p = POSITION(rng, blocked, (), tries=1000, center=centers[-1], radius=2.)
        if p is None or blocked(*p):
            raise RuntimeError("invalid point")
        points.append(p)
    shuffled = points.copy()
    random.Random(seed*7919+3733).shuffle(shuffled)
    assert Counter(points)==Counter(shuffled)
    return centers, {"sequential":tuple(points),"shuffled":tuple(shuffled)}


def spatial(points):
    distances = [math.dist(points[i],points[i+1]) for i in range(len(points)-1)
                 if i//40==(i+1)//40]
    return dict(pairs=len(distances), within_3=sum(d<=3 for d in distances),
                near_rate=sum(d<=3 for d in distances)/len(distances))


def one(seed, seconds):
    base_one = life41.one
    by_arm, meta, initial = {}, {}, []
    n = round(seconds/2)
    for arm in ("sequential","shuffled"):
        def wrapped(s, horizon, policy, density):
            emitted, local = [], {}
            def assign(_, blocked, living, tries=1000):
                assert not living and tries==1000
                if not local:
                    local["centers"], local["schedules"] = schedules(seed, n, blocked)
                p = local["schedules"][arm][len(emitted)]
                emitted.append(p)
                return p
            with patch.object(sim,"random_birth_position",assign):
                result, schedule = base_one(s,horizon,policy,density)
            assert len(emitted)==n and tuple(item[1] for item in schedule)==tuple(emitted)
            assert all(p is not None for p in emitted)
            info = dict(centers=local["centers"], schedule=schedule)
            if arm in meta:
                assert meta[arm]==info
            meta[arm]=info
            initial.append(result["initial"])
            return result,schedule
        with patch.object(life41,"one",wrapped):
            by_arm[arm]=life49.per_seed(seed,seconds)
    assert all(x==initial[0] for x in initial)
    a,b = (meta[k]["schedule"] for k in ("sequential","shuffled"))
    assert [r[::2] for r in a]==[r[::2] for r in b]
    assert Counter(r[1] for r in a)==Counter(r[1] for r in b)
    for arm in by_arm:
        by_arm[arm]["food_structure"] = spatial([r[1] for r in meta[arm]["schedule"]])
        by_arm[arm]["schedule"] = meta[arm]["schedule"]
    return dict(seed=seed,centers=meta["sequential"]["centers"],arms=by_arm)


def aggregate(rows):
    a,b=([r["arms"][arm] for r in rows] for arm in ("sequential","shuffled"))
    deltas=[x["food_structure"]["near_rate"]-y["food_structure"]["near_rate"]
            for x,y in zip(a,b)]
    environmental_gate=sum(d>=.20 for d in deltas)>=6
    memory_a,memory_b=(life49.aggregate(items) for items in (a,b))
    for report in (memory_a,memory_b):
        report.pop("per_world")
    paired=[x["advantage"]-y["advantage"] for x,y in zip(a,b)
            if x["paired"]>=20 and y["paired"]>=20]
    return dict(environmental_gate=environmental_gate,paired_near_delta=deltas,
                mean_near_delta=mean(deltas),sequential=memory_a,shuffled=memory_b,
                comparative_adequate=len(paired),comparative_sample_deltas=paired,
                per_world=rows)


def self_test():
    from unittest.mock import Mock
    blocker = lambda x,y: not (1<x<21 and 1<y<21)
    a,r=schedules(991,120,blocker)
    assert schedules(991,120,blocker)==(a,r)
    assert len(a)==3 and len(set(r["sequential"]))==120
    assert all(math.dist(x,y)>=6 for i,x in enumerate(a) for y in a[i+1:])
    assert all(not blocker(*x) for x in r["sequential"])
    assert Counter(r["sequential"])==Counter(r["shuffled"])
    assert spatial([(0,0),(1,0),(5,0)])["near_rate"]==.5
    with patch(__name__+".POSITION", Mock(return_value=None)):
        try:
            schedules(991,120,blocker)
        except RuntimeError as err:
            assert "separated region" in str(err)
        else:
            raise AssertionError("invalid geometry must fail")
    life49.self_test()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--fixtures",action="store_true")
    args=p.parse_args()
    self_test()
    if not args.fixtures:
        if not args.out:
            p.error("--out required")
        d=aggregate([one(s,100 if args.smoke else 240)
                     for s in ((42619,) if args.smoke else SEEDS)])
        args.out.write_text(json.dumps(d,indent=2,allow_nan=False)+"\n")
        d["per_world"]=[{**r,"arms":{a:{k:v for k,v in x.items() if k!="schedule"}
                                   for a,x in r["arms"].items()}} for r in d["per_world"]]
        print(("BAI_LIFE50_SMOKE " if args.smoke else "BAI_LIFE50_SUMMARY ")
              +json.dumps(d,allow_nan=False),flush=True)
