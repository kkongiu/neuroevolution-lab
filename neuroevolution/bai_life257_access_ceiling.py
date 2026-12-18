"""LIFE257: privileged food-location witness to separate access from supply."""
import argparse,itertools,json,math,statistics as st
from collections import defaultdict
from pathlib import Path
from neuroevolution import bai_life222_feasibility as base

SEEDS=range(297100,297112)
WORLDS=(55307,55331)
DOSES=(3,9)
ARMS=('native','local','witness')
HORIZON=720

def group(s,w,d,t):
    g={a:base.trial(s,w,d,a,seconds=t) for a in ARMS}
    for r in g.values():
        for k in ('founders','pulses','scheduled_food_units'):assert r[k]==g['native'][k]
        trace=r.pop('trace')
        tail=[v for v in trace if v['time']>=t-180]
        r['tail_neutral']=r['balanced'] and len(tail)>=180 and all(
            len(v['energy'])==2 and min(v['energy'].values())>=90-base.TOL for v in tail)
        r['minutes']=[{k:v[k] for k in ('time','energy')} for v in trace
                      if abs(v['time']/60-round(v['time']/60))<1e-8]
        r['min_final']=min(x['energy'] if x['alive'] else 0. for x in r['records'])
    return g

def contrast(g,ref):
    a,b=g['witness'],g[ref]
    return (a['min_final']-b['min_final'], a['meals']-b['meals'],
            int(a['balanced'])-int(b['balanced']),int(a['alive']==2)-int(b['alive']==2))

def ci(v):
    m=st.mean(v); h=2.200985*st.stdev(v)/math.sqrt(12)
    return dict(mean=m,low=m-h,high=m+h,by_seed=v)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('test','run'))
    args=p.parse_args()
    if args.mode=='test':
        g=group(297999,WORLDS[0],9,40)
        assert not any(x['tail_neutral'] for x in g.values())
        assert len(contrast(g,'local'))==4
        print('LIFE257 fixtures passed');return
    rows=[];by=defaultdict(list)
    for s,w,d in itertools.product(SEEDS,WORLDS,DOSES):
        g=group(s,w,d,HORIZON);rows.append(dict(seed=s,world=w,dose=d,arms=g))
        for ref in ('native','local'):
            for k,n in zip(('min_reserve','meals','both_neutral','both_alive'),contrast(g,ref)):
                by[d,ref,k,s].append(n)
    out={}
    for d,ref in itertools.product(DOSES,('native','local')):
        e={k:ci([st.mean(by[d,ref,k,s]) for s in SEEDS]) for k in
           ('min_reserve','meals','both_neutral','both_alive')}
        out[f'{d}/{ref}']=e|dict(access_signal=e['min_reserve']['mean']>=10
            and e['min_reserve']['low']>0 and e['meals']['low']>0 and e['both_alive']['low']>=-.05)
    cells={}
    for d,a in itertools.product(DOSES,ARMS):
        g=[r['arms'][a] for r in rows if r['dose']==d]
        cells[f'{d}/{a}']=dict(episodes=len(g),both_alive=sum(x['alive']==2 for x in g),
            both_neutral=sum(x['balanced'] for x in g),tail_neutral=sum(x['tail_neutral'] for x in g),
            net_mean=st.mean(x['energy']-180 for x in g))
    path=Path('life257-output');path.mkdir(exist_ok=True)
    s=dict(episodes=3*len(rows),triples=len(rows),effects=out,cells=cells,
           strongest_reference='local',promotion=False)
    for name,obj in [('worlds',rows),('summary',s)]:
        (path/(name+'.json')).write_text(json.dumps(obj,separators=(',',':'),allow_nan=False)+'\n')
    print(s)
if __name__=='__main__':main()
