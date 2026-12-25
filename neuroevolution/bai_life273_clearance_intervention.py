"""LIFE273: single post-clearance steering intervention in simulation only."""
import argparse
from collections import Counter
from itertools import product
import json
import math
from pathlib import Path
import random
from statistics import mean, median
from unittest.mock import patch

from neuroevolution import bai_life269_recontact as prior
from neuroevolution import bai_life272_replication as replication

DT=prior.DT
TICKS=round(.2/DT)
HORIZON=prior.HORIZON
ARMS=("ordinary","away","mirror")
SEEDS=range(313200,313344)
WORLDS=(57241,57251,57269)
BATCH=24
BATCHES=tuple(range(6))
SIM=prior.prior.prior.parent.SIM
BASE=prior.prior.prior.parent.prior.BASE_AGENT
STEER=prior.prior.prior.parent.prior.steering
TOL=prior.prior.prior.parent.prior.TOL

def command(angle,arm):
    thrust,turn=STEER(angle)
    return (thrust,turn if arm=="away" else -turn)

def protect_ok(a,request):
    b=a.w.body
    if b.prev_collision:
        return False
    t,s=SIM.aq.c.thermal_sense(a.w,1.)
    return (SIM.aq.c.protect(a.baseline,t,s,"priority")[1]<=0
        and SIM.aq.c.protect(request,t,s,"priority")[1]<=0)

def observe(seed,world,arm,horizon=HORIZON):
    assert arm in ARMS
    log=prior.Audit()
    move0,decide0,separate0=BASE.move_at,BASE.decide,SIM.separate
    snapshots={}
    selection=None
    trace=[]
    stopped=False
    tick=None

    def decide(a,food,snapshot,t,mode):
        k=a.individual.individual_id
        snapshots[k]=(round(t/DT),{p.id:tuple(p.position) for p in snapshot},a.w.body.heading)
        return decide0(a,food,snapshot,t,mode)

    def move(a,t,**kwargs):
        nonlocal selection,stopped,tick
        tick=round(t/DT)
        if selection is None:
            eligible=sorted((k,r) for k,r in log.active.items() if r["start"]==tick
                and r["at_clear"]["peer"] is not None
                and 0<r["at_clear"]["peer_gap"]<=prior.NEAR_PEER)
            if eligible:
                k,r=eligible[0]
                seen,positions,heading=snapshots[k]
                peer=r["at_clear"]["peer"]
                assert seen==tick
                p,q=positions[k],positions[peer]
                assert abs(math.dist(p,q)-r["at_clear"]["peer_gap"])<1e-8
                angle=math.atan2(p[1]-q[1],p[0]-q[0])-heading
                angle=math.atan2(math.sin(angle),math.cos(angle))
                selection=dict(key=k,peer=peer,tick=tick,energy=r["energy"],
                    p=p,q=q,heading=heading,angle=angle,gap=math.dist(p,q))
        if selection is None or a.individual.individual_id!=selection["key"]:
            return move0(a,t,**kwargs)
        offset=tick-selection["tick"]
        if not 0<=offset<TICKS:
            return move0(a,t,**kwargs)
        old=a.baseline
        # Both experimental requests have the same forward drive and absolute turn.
        away,mirror=command(selection["angle"],"away"),command(selection["angle"],"mirror")
        assert away[0]==mirror[0] and abs(away[1])==abs(mirror[1])
        safe=protect_ok(a,away) and protect_ok(a,mirror)
        stopped=stopped or not safe
        requested=old if arm=="ordinary" else away if arm=="away" else mirror
        applied=arm!="ordinary" and not stopped
        pos=(a.w.body.x,a.w.body.y)
        cost=a.cost
        try:
            if applied:a.baseline=requested
            result=move0(a,t,**kwargs)
        finally:
            a.baseline=old
        trace.append(dict(offset=offset,safe=safe,applied=applied,baseline=old,
            away=away,mirror=mirror,request=requested if applied else old,
            cost=a.cost-cost, wall=bool(result["collision"]), before=pos,
            proposed=(a.w.body.x,a.w.body.y)))
        return result

    def separate(agents,old,collision_pairs=None):
        hits=separate0(agents,old,collision_pairs)
        if selection is not None and 0<=tick-selection["tick"]<TICKS:
            key,peer=selection["key"],selection["peer"]
            pos={a.individual.individual_id:(a.w.body.x,a.w.body.y) for a in agents}
            record=next((x for x in trace if x["offset"]==tick-selection["tick"]),None)
            if record is not None:
                record.update(peer_contact=key in hits,after=pos[key],
                    actual_gap=math.dist(pos[key],pos[peer]) if peer in pos else None)
        return hits

    with patch.object(prior,"Audit",return_value=log),patch.object(BASE,"decide",decide),patch.object(BASE,"move_at",move),patch.object(SIM,"separate",separate):
        raw,audit=prior.observe(seed,world,horizon)
    for p in raw["records"]:
        assert abs(90-p["cost"]+p["gain"]-p["energy"])<=TOL
    event=None
    if selection:
        event=next(e for e in audit["recovery"][selection["key"]] if e["start"]==selection["tick"])
        outcome,first=prior.prior.classify(event,3)
        event=dict(outcome=outcome,first=first,follow_ticks=event["follow_ticks"],
            meal_count_10s=event["all_meals"],low_meal_count_10s=event["low_meals"])
        assert trace and trace[0]["offset"]==0 and len(trace)<=TICKS
        assert all(not x["applied"] or x["safe"] for x in trace)
        assert not any(x["applied"] for x in trace) or arm!="ordinary"
        assert not any(x["applied"] for i,x in enumerate(trace) if any(not y["safe"] for y in trace[:i+1]))
    else:assert not trace
    return dict(raw=raw,selection=selection,event=event,trace=trace)

def group(seed,world,horizon=HORIZON):
    arms={arm:observe(seed,world,arm,horizon) for arm in ARMS}
    ref=arms["ordinary"]
    for arm,a in arms.items():
        for k in ("founders","pulses","scheduled_food_units"):assert a["raw"][k]==ref["raw"][k]
        assert a["selection"]==ref["selection"],"Differing pre-intervention trigger"
        if ref["selection"] is None:assert a["raw"]==ref["raw"],"No-trigger arm altered trajectory"
        if a["trace"]:
            assert a["trace"][0]["baseline"]==ref["trace"][0]["baseline"]
            assert a["trace"][0]["away"]==ref["trace"][0]["away"]
            assert a["trace"][0]["mirror"]==ref["trace"][0]["mirror"]
    # Preserve same paired worlds and all assigned observations including protected/censored.
    return dict(seed=seed,world=world,arms=arms)

def expected(batch=None):
    if batch is not None:
        assert batch in BATCHES
    seeds=SEEDS if batch is None else range(SEEDS.start+batch*BATCH,SEEDS.start+(batch+1)*BATCH)
    return set(product(seeds,WORLDS))

def check(rows,batch=None):
    ids=[(r["seed"],r["world"]) for r in rows]
    if len(ids)!=len(set(ids)) or set(ids)!=expected(batch):raise ValueError("Invalid group matrix")
    for r in rows:
        if set(r["arms"])!=set(ARMS):raise ValueError("Missing or unexpected arm")
        if not all(r["arms"][a]["selection"]==r["arms"]["ordinary"]["selection"] for a in ARMS):raise ValueError("Unmatched trigger")

def interval(values,seed=273):
    if not values:return dict(mean=None,low=None,high=None,n=0)
    rng=random.Random(seed)
    sim=sorted(mean(rng.choices(values,k=len(values))) for _ in range(4000))
    return dict(mean=mean(values),low=sim[99],high=sim[3900],n=len(values))

def summary(rows):
    eligible=[r for r in rows if r["arms"]["ordinary"]["selection"] is not None]
    cells={}
    for arm in ARMS:
        rr=[r["arms"][arm] for r in eligible]
        g=[a["selection"]["gap"]-a["trace"][-1]["actual_gap"] for a in rr
            if len(a["trace"])==TICKS and a["trace"][-1]["actual_gap"] is not None]
        cells[arm]=dict(outcomes=Counter(a["event"]["outcome"] for a in rr),
            triggered=len(rr),seeds=len({r["seed"] for r in eligible}),
            episodes_applied=sum(any(x["applied"] for x in a["trace"]) for a in rr),
            applied_ticks=sum(x["applied"] for a in rr for x in a["trace"]),
            protection_stops=sum(any(not x["safe"] for x in a["trace"]) for a in rr),
            full_prefix_geometry=len(g),net_closing_median=median(g) if g else None,
            mean_prefix_cost=mean(sum(x["cost"] for x in a["trace"]) for a in rr) if rr else None,
            endpoint_meals=sum(a["raw"]["meals"] for a in rr),
            endpoint_cost=sum(a["raw"]["cost"] for a in rr),
            endpoint_energy=sum(a["raw"]["energy"] for a in rr),
            endpoint_alive=sum(a["raw"]["alive"] for a in rr),
            endpoint_contacts=sum(a["raw"]["contacts"] for a in rr))
    effects={}
    def metrics(x):
        o=x["event"]["outcome"]
        return dict(meal_first=int(o=="meal_first"),block_first=int(o=="block_first"),
            censored=int(o=="censored_before_either"),meals=x["raw"]["meals"],
            energy=x["raw"]["energy"]-180,cost=x["raw"]["cost"],alive=x["raw"]["alive"],contacts=x["raw"]["contacts"])
    for arm,ref in (("away","ordinary"),("away","mirror"),("mirror","ordinary")):
        groups={}
        paired=Counter()
        for r in eligible:
            a,b=r["arms"][arm],r["arms"][ref]
            paired[f'{a["event"]["outcome"]}/{b["event"]["outcome"]}']+=1
            aa,bb=metrics(a),metrics(b)
            groups.setdefault(r["seed"],[]).append({k:aa[k]-bb[k] for k in aa})
        effects[f"{arm}/{ref}"]=dict(paired_outcomes=paired,
            seed_cluster_effect={k:interval([mean(x[k] for x in g) for g in groups.values()])
                for k in ("meal_first","block_first","censored","meals","energy","cost","alive","contacts")})
    return dict(groups=len(rows),episodes=len(rows)*len(ARMS),triggered_groups=len(eligible),
        triggered_seeds=len({r["seed"] for r in eligible}),cells=cells,effects=effects,
        interpretation="Paired simulation interventions; mirror is equal requested effort, not guaranteed realized work, and can also separate. Seed-cluster bootstrap descriptive, no biological or policy inference.",
        training=False,promotion=False,native_controller_changed=False)

def smoke():
    assert TICKS==4 and not set(SEEDS)&set(replication.SEEDS) and not set(WORLDS)&set(replication.WORLDS)
    assert len(expected())==432 and all(len(expected(b))==72 for b in BATCHES)
    for angle in (-math.pi,-1.,-.1,0.,.1,1.,math.pi):
        a,b=command(angle,"away"),command(angle,"mirror")
        assert a[0]==b[0] and a[1]==-b[1]
    fixture=(309209,56807)
    g=group(*fixture)
    raw,audit=prior.observe(*fixture,HORIZON)
    assert g["arms"]["ordinary"]["raw"]==raw
    assert g["arms"]["ordinary"]["selection"] is not None
    assert len(g["arms"]["ordinary"]["trace"])==TICKS
    assert any(x["applied"] for x in g["arms"]["away"]["trace"])
    assert any(x["applied"] for x in g["arms"]["mirror"]["trace"])
    s=summary([g])
    assert s["triggered_groups"]==1 and s["episodes"]==3 and len(s["effects"])==3
    assert all(sum(x["outcomes"].values())==1 for x in s["cells"].values())
    no=group(313090,57241,1.)
    assert no["arms"]["ordinary"]["selection"] is None
    fake=[dict(seed=s,world=w,arms={a:{"selection":None} for a in ARMS}) for s,w in sorted(expected(0))]
    check(fake,0)
    for bad in (fake[:-1],fake+[fake[0]],fake[:-1]+[dict(seed=1,world=2,arms=fake[0]["arms"])]):
        try:check(bad,0)
        except ValueError:pass
        else:raise AssertionError("Corruption accepted")
    print("LIFE273 native parity, matched trigger, protections, exact command matching and matrix integrity passed",flush=True)

def run(batch):
    rows=[]
    for seed,world in sorted(expected(batch)):
        rows.append(group(seed,world))
    check(rows,batch)
    out=Path("life273-parts");out.mkdir(exist_ok=True)
    (out/f"part-{batch}.json").write_text(json.dumps(rows,allow_nan=False)+"\n")
    print(json.dumps(summary(rows)),flush=True)

def combine(folder):
    paths=list(Path(folder).rglob("part-*.json"))
    if len(paths)!=len(BATCHES) or {p.name for p in paths}!={f"part-{b}.json" for b in BATCHES}:
        raise ValueError("Incomplete partition matrix")
    rows=[];parts={}
    for path in sorted(paths,key=lambda p:p.name):
        batch=int(path.stem.split("-")[-1]);part=json.loads(path.read_text())
        check(part,batch);rows.extend(part);parts[str(batch)]=summary(part)
    check(rows);s=summary(rows);s["partitions"]=parts
    out=Path("life273-output");out.mkdir(exist_ok=True)
    for n,obj in (("summary",s),("worlds",rows)):
        (out/(n+".json")).write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    print(json.dumps(s),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("test","run","combine"));p.add_argument("--batch",type=int,choices=BATCHES)
    p.add_argument("--parts",default="life273-parts");args=p.parse_args()
    if args.mode=="test":return smoke()
    if args.mode=="combine":return combine(args.parts)
    if args.batch is None:p.error("--batch required")
    return run(args.batch)
if __name__=="__main__":main()
