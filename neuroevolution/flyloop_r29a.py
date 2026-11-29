"""R29A: homogeneous, spatially distributed food with equal total supply."""
import argparse,json
from dataclasses import replace
from pathlib import Path
from neuroevolution import flyloop_integrated as integrated, flyloop_food_field as fields
from neuroevolution import flyloop_energy_audit as old

SEEDS=integrated.SEEDS
CONTEXTS=((45100,0),(45107,1))
ARMS=integrated.ARMS
ENERGIES=integrated.ENERGIES
SATIETY=integrated.SATIETY
COUNTS=fields.COUNTS

def episode(seed,arm,env,layout,energy,satiety,count):
    g=replace(integrated.sat.genotype(seed,arm,satiety),inertial=True)
    kw=dict(initial_energy=energy,cost_mode='work',seed_label=seed,arm_label=arm)
    r,bins,corrections=integrated.episode(g,env,layout,food_count=count,**kw)
    if count==1:
        ref,refbins,refcorrections=integrated.episode(g,env,layout,**kw)
        normalized=dict(r,meals=[{k:v for k,v in m.items() if k!='source'} for m in r['meals']])
        assert normalized==ref and bins==refbins and corrections==refcorrections
    assert [(t,q) for t,_,q in r['plan']]==[(t,q) for t,_,q in integrated.aq.schedule(r['source'],'renew10',integrated.aq.HORIZON)]
    sites=tuple(sorted({p for _,p,_ in r['plan']}))
    assert len(sites)==count
    available={p:0 for p in sites}
    for tick,p,_ in r['plan']:
        if tick<r['steps']:available[p]+=1
    consumed={p:0 for p in sites}
    for m in r['meals']:
        consumed[m['source']]+=1
    assert all(consumed[p]<=available[p] for p in sites)
    assert sum(available.values())==r['births']
    assert sum(available[p]-consumed[p] for p in sites)==r['remaining']
    return dict(seed=seed,arm=arm,env=env,layout=layout,initial_energy=energy,
        satiety=satiety,count=count,plan=r['plan'],plan_hash=r['plan_hash'],
        survived=r['survived'],meals=len(r['meals']),first_meal=r['first_meal_restricted'],
        final_energy=r['final_energy'],damage=r['thermal_damage'],distance=r['distance'],
        rotation=r['rotation'],cost=r['metabolic_cost'],steps=r['steps'],bins=bins,
        corrections=corrections,distinct_sites=sum(v>0 for v in consumed.values()),
        site_switches=sum(a['source']!=b['source'] for a,b in zip(r['meals'],r['meals'][1:])),
        supplied=r['births'],remaining=r['remaining'],gain=sum(m['gain'] for m in r['meals']),
        site_counts=[dict(position=p,supplied=available[p],consumed=consumed[p]) for p in sites])

def shard(seed,out):
    rows=[episode(seed,a,e,l,q,s,c) for a in ARMS for e,l in CONTEXTS
        for q in ENERGIES for s in SATIETY for c in COUNTS]
    p=Path(out);p.mkdir(parents=True,exist_ok=True)
    (p/f'{seed}.json').write_text(json.dumps(rows,sort_keys=True,separators=(',',':'),allow_nan=False))
    print(seed,len(rows),flush=True)

def aggregate(rows):
    return dict(**old.aggregate(rows),**{k:sum(r[k] for r in rows)/len(rows) for k in
        ('distinct_sites','site_switches','supplied','remaining','gain','corrections')})

def combine(directory):
    rows=[]
    for seed in SEEDS:
        paths=list(Path(directory).rglob(f'{seed}.json'));assert len(paths)==1
        part=json.loads(paths[0].read_text())
        expected={(seed,a,e,l,q,s,c) for a in ARMS for e,l in CONTEXTS
            for q in ENERGIES for s in SATIETY for c in COUNTS}
        assert len(part)==len(expected)
        assert {(r['seed'],r['arm'],r['env'],r['layout'],r['initial_energy'],r['satiety'],r['count']) for r in part}==expected
        rows.extend(part)
    for env,layout in CONTEXTS:
        for count in COUNTS:
            assert len({r['plan_hash'] for r in rows if r['env']==env and r['layout']==layout and r['count']==count})==1
    summary={str(e):{f'{s}/{c}':aggregate([r for r in rows if r['initial_energy']==e and r['satiety']==s and r['count']==c])
        for s in SATIETY for c in COUNTS} for e in ENERGIES}
    return dict(summary=summary,rows=rows,diagnostic_only=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int);p.add_argument('--out',required=True);p.add_argument('--combine');a=p.parse_args()
    if a.combine:
        d=combine(a.combine);Path(a.out).write_text(json.dumps(d,sort_keys=True,separators=(',',':'),allow_nan=False))
        print(json.dumps(d['summary'],indent=2))
    else:
        assert a.seed in SEEDS;shard(a.seed,a.out)
