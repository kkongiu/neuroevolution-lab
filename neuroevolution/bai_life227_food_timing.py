"""LIFE227 isolated food schedule diagnostic."""
import argparse, itertools, json, platform, statistics, time
from pathlib import Path
from unittest.mock import patch
from neuroevolution import bai_life222_feasibility as base

sim=base.sim
SEEDS=range(267000,267016)
ARMS=('native','late','early')
WORLDS=base.WORLDS
DOSES=(5,12)
SECONDS=240

def trial(seed,world,dose,arm,seconds=SECONDS):
    field=sim.enc.fields
    original=field.plan
    end=int(seconds*10)-1
    def planned(*args,**kwargs):
        raw=tuple(original(*args,**kwargs))
        def when(t):
            if t==0 or arm=='native':return t
            return t//2 if arm=='early' else (end+t)//2
        return tuple((when(t),p,q) for t,p,q in raw)
    with patch.object(field,'plan',planned):
        return base.trial(seed,world,dose,'native',seconds)|{'arm':arm}

def compare(v,seconds=SECONDS):
    n=v['native']
    t=v['early']
    assert all(x['founders']==n['founders'] and [p[1:] for p in x['pulses']]==[p[1:] for p in n['pulses']] and x['scheduled_food_units']==n['scheduled_food_units'] for x in v.values())
    def alive_at(r):
        return r['alive']==2 and r['reason']=='horizon' and abs(r['seconds']-seconds)<=base.TOL
    pairs=[]
    for arm in ARMS[:2]:
        c=v[arm]
        pairs.append(dict(seed=n['seed'],world=n['world'],dose=n['dose'],control=arm,
            net=(t['gain']-t['cost'])-(c['gain']-c['cost']),gain=t['gain']-c['gain'],
            both_alive=int(alive_at(t))-int(alive_at(c)),contacts=t['contacts']-c['contacts'],
            balanced=int(t['balanced'])-int(c['balanced'])))
    return pairs

def stat(seq):
    m=statistics.mean(seq)
    h=2.13145*statistics.stdev(seq)/4
    return dict(mean=m,low=m-h,high=m+h)

def run(out):
    start=time.perf_counter()
    rows=[]; pairs=[]
    for s,w,d in itertools.product(SEEDS,WORLDS,DOSES):
        v={a:trial(s,w,d,a) for a in ARMS}
        pairs.extend(compare(v))
        rows.extend(v.values())
    assert len(rows)==192 and len(pairs)==128
    metrics=('net','gain','both_alive','contacts','balanced')
    results={a:{m:stat([statistics.mean(r[m] for r in pairs if r['control']==a and r['seed']==s)
                             for s in SEEDS]) for m in metrics} for a in ARMS[:2]}
    summary=dict(stage=227,episodes=len(rows),python=platform.python_version(),runtime_s=time.perf_counter()-start,
        matched_packet_geometry=True,paired=results,
        gate=dict(net_over_both=all(x['net']['low']>0 for x in results.values()),
            intake_noninferior=all(x['gain']['low']>=-12 for x in results.values()),
            survival_noninferior=all(x['both_alive']['low']>=-.05 for x in results.values()),
            contacts_noninferior=all(x['contacts']['high']<=100 for x in results.values())),promotion=False)
    out.mkdir(parents=True,exist_ok=True)
    for name,value in [('summary.json',summary),('world-results.json',rows),('paired.json',pairs)]:
        (out/name).write_text(json.dumps(value,allow_nan=False,separators=(',',':')))
    print(json.dumps(summary,allow_nan=False))

def test():
    a=(267990,WORLDS[0],5)
    v={k:trial(*a,k,48) for k in ARMS}
    assert v['native']==base.trial(*a,'native',48)
    assert v['early']==trial(*a,'early',48)
    times=[[x[0] for x in v[k]['pulses']] for k in ('early','native','late')]
    assert len(times[0])>=2
    assert all(t[0]==0 for t in times)
    assert all(e<n<l for e,n,l in zip(*(t[1:] for t in times)))
    assert len(compare(v,48))==2
    print('LIFE227 fixtures passed')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('test','run'))
    p.add_argument('out',nargs='?',default='life227-output')
    a=p.parse_args()
    if a.mode=='test': test()
    else: run(Path(a.out))
