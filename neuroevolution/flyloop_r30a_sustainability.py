"""R30A4: finite-horizon sustainability diagnostic, not proof of ecological equilibrium."""
import argparse,json,math
from pathlib import Path
from neuroevolution import flyloop_r30a_lifecycle as life

SEEDS=life.SEEDS
CONTEXTS=(48200,48201,48300,48301)
INTERVALS=(2,3,5,10)
MODES=life.MODES
HORIZON=2400
LIMIT=48
SECONDS=HORIZON*4*life.DT

def trial(seed,env,interval,mode,horizon=HORIZON):
    r=life.episode(seed,env,interval,mode,horizon=horizon,limit=LIMIT)
    elapsed=r['seconds']
    ticks=round(elapsed/life.DT)
    assert r['supplied']==len(range(0,ticks,20*interval))
    assert r['meals']<=r['supplied']
    assert len(r['records'])==2+len(r['births'])
    assert len(r['deaths'])+r['alive']==len(r['records'])
    assert r['reason']!='safety_cap' or len(r['records'])==LIMIT
    assert abs(180.-r['cost']+r['gain']-6*len(r['births'])-r['energy'])<1e-6
    total=horizon*4*life.DT
    midpoint=total/2
    # Actual lifespans are integrated, including founders' pre-existing age
    # only from the start of this observation. Dead animals remain in the ledger.
    animal_seconds=sum(max(0.,(o['death'] if o['death'] is not None else elapsed)-max(0.,o['born']))
        for o in r['records'])
    r['animal_seconds']=animal_seconds
    r['energy_per_animal_second']=r['gain']/animal_seconds if animal_seconds else None
    r['births_early']=sum(b['time']<=midpoint for b in r['births'])
    r['births_late']=sum(b['time']>midpoint for b in r['births'])
    r['deaths_early']=sum(d['time']<=midpoint for d in r['deaths'])
    r['deaths_late']=sum(d['time']>midpoint for d in r['deaths'])
    r['late_reproducing']=any(b['time']>midpoint for b in r['births'])
    r['extinct']=r['alive']==0
    r['censored']=r['reason']=='safety_cap'
    r['active_at_end']=not r['censored'] and r['alive']>0
    # One-second snapshots: after extinction the missing observations are
    # known zero. Do not extrapolate past a safety cap.
    tail=[x['alive'] for x in r['trace'] if x['time']>total*.75]
    r['last_quarter_population']=None if r['censored'] else sum(tail)/max(1,int(total)-int(total*.75))
    return r

def aggregate(rows):
    n=len(rows)
    uncapped=[r for r in rows if not r['censored']]
    n2=len(uncapped)
    return dict(n=n,censored=n-n2,completed=n2,
        births=sum(len(r['births']) for r in rows)/n,
        birth_rate_late=sum(r['late_reproducing'] for r in uncapped)/n2 if n2 else None,
        deaths=sum(len(r['deaths']) for r in rows)/n,
        g2=sum(r['max_generation']>=2 for r in rows)/n,
        g3=sum(r['max_generation']>=3 for r in rows)/n,
        max_generation=max(r['max_generation'] for r in rows),
        offspring_fed=sum(r['offspring_fed'] for r in rows),
        offspring_mature=sum(r['offspring_mature'] for r in rows),
        offspring_reproduced=sum(r['offspring_reproduced'] for r in rows),
        extinction=sum(r['extinct'] for r in uncapped)/n2 if n2 else None,
        alive_at_end=sum(r['alive'] for r in uncapped)/n2 if n2 else None,
        last_quarter_population=sum(r['last_quarter_population'] for r in uncapped)/n2 if n2 else None,
        mean_births_early=sum(r['births_early'] for r in uncapped)/n2 if n2 else None,
        mean_births_late=sum(r['births_late'] for r in uncapped)/n2 if n2 else None,
        peak=max(r['peak'] for r in rows),
        assimilated_per_animal_second=sum(r['gain'] for r in rows)/sum(r['animal_seconds'] for r in rows),
        offered_energy_per_second=12./rows[0]['interval'])

def shard(seed,out):
    rows=[trial(seed,e,i,m) for e in CONTEXTS for i in INTERVALS for m in MODES]
    p=Path(out);p.mkdir(parents=True,exist_ok=True)
    (p/f'{seed}.json').write_text(life.m.genetics.canonical(rows))
    print(seed,len(rows),flush=True)

def combine(directory):
    rows=[]
    for seed in SEEDS:
        paths=list(Path(directory).rglob(f'{seed}.json'));assert len(paths)==1
        part=json.loads(paths[0].read_text())
        expected={(seed,e,i,m) for e in CONTEXTS for i in INTERVALS for m in MODES}
        assert len(part)==len(expected)
        assert {(r['seed'],r['env'],r['interval'],r['mode']) for r in part}==expected
        rows.extend(part)
    summary={f'{i}/{m}':aggregate([r for r in rows if (r['interval'],r['mode'])==(i,m)])
        for i in INTERVALS for m in MODES}
    context_summary={str(e):{f'{i}/{m}':aggregate([r for r in rows if (r['env'],r['interval'],r['mode'])==(e,i,m)])
        for i in INTERVALS for m in MODES} for e in CONTEXTS}
    return dict(summary=summary,context_summary=context_summary,rows=rows,diagnostic_only=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int);p.add_argument('--combine');p.add_argument('--out',required=True);a=p.parse_args()
    if a.combine:
        r=combine(a.combine);Path(a.out).write_text(life.m.genetics.canonical(r));print(json.dumps(r['summary'],indent=2))
    else:
        assert a.seed in SEEDS;shard(a.seed,a.out)
