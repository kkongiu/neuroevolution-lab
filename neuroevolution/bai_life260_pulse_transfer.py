"""LIFE260: hold out uneven pulse timing while preserving dose and source order."""
import argparse,itertools,json,math,statistics as st
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch
from neuroevolution import bai_life259_coarse_access as prior

SEEDS=range(300100,300112)
WORLDS=(55603,55639)
ARMS=('local','coarse')
SCHEDULES=('regular','uneven')
HORIZON=720
DELAY_RAW=120

def stagger(plan):
    r=[(t+(DELAY_RAW if i%2 else 0),p,q) for i,(t,p,q) in enumerate(plan)]
    assert all(r[j][0]<r[j+1][0] for j in range(len(r)-1))
    return r

def trial(s,w,a,schedule,seconds):
    fields=prior.sim.enc.fields
    original=fields.plan
    def plan(*args,**kwargs):
        return stagger(tuple(original(*args,**kwargs)))
    if schedule=='uneven':
        with patch.object(fields,'plan',plan):
            r=prior.trial(s,w,3,a,seconds=seconds)
    else:r=prior.trial(s,w,3,a,seconds=seconds)
    trace=r.pop('trace')
    tail=[x for x in trace if x['time']>=seconds-180]
    r['tail_neutral']=r['balanced'] and len(tail)>=180 and all(
        len(x['energy'])==2 and min(x['energy'].values())>=90-prior.TOL for x in tail)
    r['min_final']=min(x['energy'] if x['alive'] else 0 for x in r['records'])
    r['minute_checks']=[x for x in trace if abs(x['time']/60-round(x['time']/60))<1e-8]
    return r

def block(s,w,seconds):
    rows={b:{a:trial(s,w,a,b,seconds) for a in ARMS} for b in SCHEDULES}
    ref=rows['regular']['local']
    for b,g in rows.items():
        for r in g.values():
            assert r['founders']==ref['founders'] and r['scheduled_food_units']==ref['scheduled_food_units']
            assert r['pulses']==(stagger(ref['pulses']) if b=='uneven' else ref['pulses'])
    return rows

def fixtures():
    assert stagger([(0,0,0),(200,1,1),(400,2,2),(600,3,3)])==[(0,0,0),(320,1,1),(400,2,2),(720,3,3)]
    r=block(300999,WORLDS[0],80)
    assert r['regular']['coarse']['scheduled_food_units']==r['uneven']['coarse']['scheduled_food_units']
    print('LIFE260 fixtures passed')

def ci(xs):
    m=st.mean(xs);h=2.200985*st.stdev(xs)/math.sqrt(12)
    return dict(mean=m,low=m-h,high=m+h,by_seed=xs)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('test','run'))
    if p.parse_args().mode=='test':return fixtures()
    rows=[]; by=defaultdict(list)
    for s,w in itertools.product(SEEDS,WORLDS):
        g=block(s,w,HORIZON);rows.append(dict(seed=s,world=w,schedules=g))
        for b in SCHEDULES:
            a,r=g[b]['coarse'],g[b]['local']
            for k,n in [('min_reserve',a['min_final']-r['min_final']),('meals',a['meals']-r['meals']),
                        ('net',a['energy']-r['energy']),('alive',int(a['alive']==2)-int(r['alive']==2))]:
                by[b,k,s].append(n)
    out={}
    for b in SCHEDULES:
        e={k:ci([st.mean(by[b,k,s]) for s in SEEDS]) for k in ('min_reserve','meals','net','alive')}
        out[b]=e|dict(gate=e['min_reserve']['mean']>=10 and e['min_reserve']['low']>0 and
                      e['meals']['low']>0 and e['net']['low']>=-2 and e['alive']['low']>=-.05)
    cells={}
    for b,a in itertools.product(SCHEDULES,ARMS):
        g=[r['schedules'][b][a] for r in rows]; n=len(g); live=sum(x['alive']==2 for x in g)
        neutral=sum(x['balanced'] for x in g);tail=sum(x['tail_neutral'] for x in g)
        net=st.mean(x['energy']-180 for x in g)
        cells[f'{b}/{a}']=dict(episodes=n,both_alive=live,both_neutral=neutral,tail_neutral=tail,net_mean=net,
          offered_seeds=len({r['seed'] for r in rows if r['schedules'][b][a]['offers']}),
          diagnostic_ready=live/n>=.95 and neutral/n>=.85 and tail/n>=.80 and net>=0)
    transfer=all(out[b]['gate'] and cells[f'{b}/coarse']['offered_seeds']>=10 for b in SCHEDULES)
    path=Path('life260-output');path.mkdir(exist_ok=True)
    s=dict(episodes=4*len(rows),groups=len(rows),effects=out,cells=cells,transfer=transfer,promotion=False)
    for n,obj in [('worlds',rows),('summary',s)]:
        (path/(n+'.json')).write_text(json.dumps(obj,separators=(',',':'),allow_nan=False)+'\n')
    print(s)
if __name__=='__main__':main()
