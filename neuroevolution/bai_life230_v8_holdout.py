"""LIFE230: final V8 holdout without retuning."""
import argparse,itertools,json,platform,statistics,time
from pathlib import Path
from neuroevolution import bai_life222_feasibility as base

SEEDS=range(270000,270012)
WORLDS=(50359,50513,50707)
DOSES=(5,12)
ARMS=('native','local')
END=720
TAIL=480

def endpoints(r,end=END,tail=TAIL):
    both=r['reason']=='horizon' and abs(r['seconds']-end)<=base.TOL and r['alive']==2
    snap=next((x for x in r['trace'] if abs(x['time']-tail)<=base.TOL),None)
    es=snap['energy'] if snap is not None else {}
    ids=[p['id'] for p in r['records']]
    tail_ok=both and all(k in es for k in ids)
    changes=[p['energy']-es[p['id']] for p in r['records']] if tail_ok else None
    return dict(both=both,neutral=r['balanced'],tail_nonnegative=tail_ok and min(changes)>=-base.TOL,
                neutral_and_tail=bool(r['balanced'] and tail_ok and min(changes)>=-base.TOL),
                tail_changes=changes)

def contact_metrics(r):
    # Death is stamped t+DT after the movement/contact step at time t.
    exposed=round(min([r['seconds'],*(p['death'] for p in r['records'] if p['death'] is not None)])/base.sim.DT)
    assert exposed>0 and 0<=r['contacts']<=2*exposed
    return dict(shared_ticks=exposed,contact_fraction=r['contacts']/(2*exposed))

def pair(v,end=END,tail=TAIL):
    a,b=(v[k]['result'] for k in ARMS)
    assert a['founders']==b['founders'] and a['pulses']==b['pulses']
    assert a['scheduled_food_units']==b['scheduled_food_units']
    ea,eb=(v[k]['endpoint'] for k in ARMS)
    return dict(seed=a['seed'],world=a['world'],dose=a['dose'],
        **{k:int(eb[k])-int(ea[k]) for k in ('both','neutral','tail_nonnegative','neutral_and_tail')},
        net=(b['gain']-b['cost'])-(a['gain']-a['cost']),gain=b['gain']-a['gain'],
        contacts=b['contacts']-a['contacts'],
        contact_fraction=v['local']['contact_fraction']-v['native']['contact_fraction'])

def row(s,w,d,a,end=END,tail=TAIL):
    r=base.trial(s,w,d,a,end)
    return dict(result=r,endpoint=endpoints(r,end,tail),**contact_metrics(r))

def interval(v):
    m=statistics.mean(v)
    h=2.200985*statistics.stdev(v)/len(v)**.5
    return dict(mean=m,low=m-h,high=m+h)

def run(out):
    start=time.perf_counter()
    rows=[]; pairs=[]
    for s,w,d in itertools.product(SEEDS,WORLDS,DOSES):
        v={a:row(s,w,d,a) for a in ARMS}
        pairs.append(pair(v));rows.extend(v.values())
    assert len(rows)==144 and len(pairs)==72
    keys=('both','neutral','tail_nonnegative','neutral_and_tail')
    cell={}
    for w,d,a in itertools.product(WORLDS,DOSES,ARMS):
        rr=[v for v in rows if (v['result']['world'],v['result']['dose'],v['result']['arm'])==(w,d,a)]
        assert len(rr)==12
        vals={k:sum(v['endpoint'][k] for v in rr) for k in keys}
        cell[f'{w}/{d}/{a}']=dict(episodes=len(rr),**vals,
            impossible_bound=sum(v['result']['impossible_bound'] for v in rr),
            mean_net=statistics.mean(v['result']['gain']-v['result']['cost'] for v in rr))
    effects={k:interval([statistics.mean(r[k] for r in pairs if r['seed']==s) for s in SEEDS])
             for k in (*keys,'net','gain','contacts','contact_fraction')}
    totals={}
    for arm in ARMS:
        members=[v for v in rows if v['result']['arm']==arm]
        vals={k:sum(v['endpoint'][k] for v in members) for k in keys}
        totals[arm]=dict(episodes=len(members),**vals,
            mean_net=statistics.mean(v['result']['gain']-v['result']['cost'] for v in members))
    summary=dict(stage=230,python=platform.python_version(),runtime_s=time.perf_counter()-start,
        episodes=len(rows),seconds=END,tail_start=TAIL,cell=cell,totals=totals,paired=effects,
        gate=dict(net=effects['net']['low']>0,
            joint=effects['neutral_and_tail']['low']>0,
            survival_ni=effects['both']['low']>=-.05,
            intake_ni=effects['gain']['low']>=-36,
            contact_rate_ni=effects['contact_fraction']['high']<=.015),
        promotion=False)
    out.mkdir(parents=True,exist_ok=True)
    for name,value in [('summary.json',summary),('world-results.json',rows),('paired.json',pairs)]:
        (out/name).write_text(json.dumps(value,allow_nan=False,separators=(',',':')))
    print(json.dumps(summary,allow_nan=False))

def test():
    args=(270990,WORLDS[0],5)
    v={a:row(*args,a,24,12) for a in ARMS}
    assert v['native']['result']==base.trial(*args,'native',24)
    assert v['native']['endpoint']['tail_changes'] is not None
    assert row(*args,'local',24,12)==v['local']
    assert pair(v)['seed']==args[0]
    x=v['native']['result']|{'alive':1}
    assert endpoints(x,24,12)['tail_changes'] is None
    print('LIFE230 fixtures passed')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('test','run'))
    p.add_argument('out',nargs='?',default='life230-output')
    a=p.parse_args()
    if a.mode=='test': test()
    else: run(Path(a.out))
