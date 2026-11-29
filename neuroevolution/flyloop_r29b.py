"""R29B: diagnostic two-site spacing and availability; no learning or selection."""
import argparse,json,math
from dataclasses import replace
from pathlib import Path
from neuroevolution import flyloop_r29a as previous

integrated=previous.integrated
fields=previous.fields
SEEDS=previous.SEEDS
CONTEXTS=((45100,0),(45107,1),(45101,1),(45106,0))
ARMS=previous.ARMS
ENERGIES=(10.,25.)
SATIETY=previous.SATIETY
ANGLES=(60,120,180)
TIMINGS=('regular','alternating')

def plan(w,env,layout,horizon,angle,timing):
    if angle not in ANGLES or timing not in TIMINGS:raise ValueError('invalid condition')
    if horizon%100:raise ValueError('complete 20 second blocks required')
    base=fields.plan(w,env,layout,horizon,2)
    origin=w.initial_food[0]
    cx,cy=w.lamp
    other=next(p for _,p,_ in base if p!=origin)
    theta=math.atan2(origin[1]-cy,origin[0]-cx)
    radius=math.dist(origin,w.lamp)
    theta+=math.radians(angle)*(1 if layout==0 else -1)
    target=other if angle==180 else (cx+radius*math.cos(theta),cy+radius*math.sin(theta))
    # Same pulse-to-site assignment and first food. Delay odd pulses by 5s.
    return tuple((t+(100 if timing=='alternating' and i%2 else 0),origin if p==origin else target,q)
                 for i,(t,p,q) in enumerate(base))

def episode(seed,arm,env,layout,energy,satiety,angle,timing):
    g=replace(integrated.sat.genotype(seed,arm,satiety),inertial=True)
    kw=dict(initial_energy=energy,cost_mode='work',seed_label=seed,arm_label=arm,food_count=2)
    r,bins,corrections=integrated.episode(g,env,layout,
        food_plan_factory=lambda w,e,l,h:plan(w,e,l,h,angle,timing),**kw)
    if angle==180 and timing=='regular':
        ref,refbins,refcorrections=integrated.episode(g,env,layout,**kw)
        assert r==ref and bins==refbins and corrections==refcorrections
    p=r['plan'];sites=tuple(sorted({pos for _,pos,_ in p}))
    assert len(sites)==2 and len(p)==20 and sum(q for _,_,q in p)==240.
    spacing=math.dist(*sites)
    assert abs(spacing-7*math.sin(math.radians(angle)/2))<1e-9
    supplied={site:sum(t<r['steps'] and pos==site for t,pos,_ in p) for site in sites}
    used={site:sum(m['source']==site for m in r['meals']) for site in sites}
    assert all(used[site]<=supplied[site] for site in sites)
    assert sum(supplied.values())==r['births'] and sum(used.values())==len(r['meals'])
    assert sum(supplied.values())-sum(used.values())==r['remaining']
    meals=r['meals']
    gaps=[(b['tick']-a['tick'])*integrated.aq.DT for a,b in zip(meals,meals[1:])]
    switches=[(b['tick']-a['tick'])*integrated.aq.DT for a,b in zip(meals,meals[1:]) if a['source']!=b['source']]
    return dict(seed=seed,arm=arm,env=env,layout=layout,initial_energy=energy,satiety=satiety,
        angle=angle,timing=timing,spacing=spacing,plan_hash=r['plan_hash'],
        survived=r['survived'],meals=len(meals),first_meal=r['first_meal_restricted'],
        final_energy=r['final_energy'],damage=r['thermal_damage'],distance=r['distance'],
        rotation=r['rotation'],cost=r['metabolic_cost'],steps=r['steps'],bins=bins,
        corrections=corrections,distinct_sites=sum(v>0 for v in used.values()),
        site_switches=len(switches),supplied=r['births'],remaining=r['remaining'],
        gain=sum(m['gain'] for m in meals),second_meal=len(meals)>=2,
        second_meal_restricted=meals[1]['tick']*integrated.aq.DT if len(meals)>=2 else 200.,
        first_gap=gaps[0] if gaps else None,max_gap=max(gaps) if gaps else None,
        switch_gap_sum=sum(switches),switch_gap_n=len(switches),cause=r['cause'])

def shard(seed,out):
    rows=[episode(seed,a,e,l,q,s,g,t) for a in ARMS for e,l in CONTEXTS
        for q in ENERGIES for s in SATIETY for g in ANGLES for t in TIMINGS]
    p=Path(out);p.mkdir(parents=True,exist_ok=True)
    (p/f'{seed}.json').write_text(json.dumps(rows,sort_keys=True,separators=(',',':'),allow_nan=False))
    print(seed,len(rows),flush=True)

def aggregate(rows):
    n=len(rows)
    result=previous.aggregate(rows)
    result.update(second_meal_fraction=sum(r['second_meal'] for r in rows)/n,
        second_meal_restricted=sum(r['second_meal_restricted'] for r in rows)/n,
        starvation_fraction=sum(r['cause']=='starvation' for r in rows)/n,
        mean_switch_gap=sum(r['switch_gap_sum'] for r in rows)/sum(r['switch_gap_n'] for r in rows) if sum(r['switch_gap_n'] for r in rows) else None)
    return result

def combine(directory):
    rows=[]
    for seed in SEEDS:
        paths=list(Path(directory).rglob(f'{seed}.json'));assert len(paths)==1
        part=json.loads(paths[0].read_text())
        expected={(seed,a,e,l,q,s,g,t) for a in ARMS for e,l in CONTEXTS
            for q in ENERGIES for s in SATIETY for g in ANGLES for t in TIMINGS}
        assert len(part)==len(expected)
        assert {(r['seed'],r['arm'],r['env'],r['layout'],r['initial_energy'],r['satiety'],r['angle'],r['timing']) for r in part}==expected
        rows.extend(part)
    for e,l in CONTEXTS:
        for g in ANGLES:
            for t in TIMINGS:
                assert len({r['plan_hash'] for r in rows if (r['env'],r['layout'],r['angle'],r['timing'])==(e,l,g,t)})==1
    summary={str(q):{f'{s}/{g}/{t}':aggregate([r for r in rows if (r['initial_energy'],r['satiety'],r['angle'],r['timing'])==(q,s,g,t)])
        for s in SATIETY for g in ANGLES for t in TIMINGS} for q in ENERGIES}
    return dict(summary=summary,rows=rows,diagnostic_only=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int);p.add_argument('--out',required=True);p.add_argument('--combine');a=p.parse_args()
    if a.combine:
        d=combine(a.combine);Path(a.out).write_text(json.dumps(d,sort_keys=True,separators=(',',':'),allow_nan=False))
        print(json.dumps(d['summary'],indent=2))
    else:
        assert a.seed in SEEDS;shard(a.seed,a.out)
