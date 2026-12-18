"""LIFE256: preregistered longer-horizon calibration; no policy edits."""
import argparse,itertools,json,statistics as st
from pathlib import Path
from neuroevolution import bai_life222_feasibility as base

SEEDS=range(296100,296112)
WORLDS=(55201,55217,55243)
DOSES=(3,9)
ARMS=('native','local')
HORIZON=720

def row(seed,world,dose,arm,seconds):
    r=base.trial(seed,world,dose,arm,seconds=seconds)
    trace=r.pop('trace')
    r['minute_checks']=[x for x in trace if abs(x['time']/60-round(x['time']/60))<1e-8]
    r['neutral_pair']=r['balanced']
    r['pair_net']=r['energy']-180
    tail=[x for x in trace if x['time']>=seconds-180]
    r['neutral_tail']=bool(r['balanced'] and len(tail)>=180 and all(
        len(x['energy'])==2 and min(x['energy'].values())>=90-base.TOL for x in tail))
    return r

def summarize(rows,seconds):
    expected=set(itertools.product(SEEDS,WORLDS,DOSES,ARMS))
    index={(r['seed'],r['world'],r['dose'],r['arm']):r for r in rows}
    assert len(rows)==len(index)==len(expected) and set(index)==expected
    for s,w,d in itertools.product(SEEDS,WORLDS,DOSES):
        n,l=[index[s,w,d,a] for a in ARMS]
        for k in ('founders','pulses','scheduled_food_units'):assert n[k]==l[k]
    cells={}
    for d,a in itertools.product(DOSES,ARMS):
        g=[r for r in rows if (r['dose'],r['arm'])==(d,a)]
        n=len(g); live=sum(r['alive']==2 and abs(r['seconds']-seconds)<=base.TOL for r in g)
        neutral=sum(r['neutral_pair'] for r in g);tail=sum(r['neutral_tail'] for r in g)
        mean=st.mean(r['pair_net'] for r in g)
        cells[f'{d}/{a}']=dict(episodes=n,both_live=live,both_neutral=neutral,
            neutral_tail=tail,pair_net_mean=mean,impossible_intake_floor=sum(r['impossible_bound'] for r in g),
            diagnostic_ready=live/n>=.95 and mean>=0 and neutral/n>=.85 and tail/n>=.80)
    return dict(seconds=seconds,episodes=len(rows),cells=cells,promotion=False)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('test','run'))
    args=p.parse_args()
    if args.mode=='test':
        n,l=[row(296999,WORLDS[0],3,a,40) for a in ARMS]
        assert n['founders']==l['founders'] and n['pulses']==l['pulses']
        assert not n['neutral_tail'] and not l['neutral_tail']
        print('LIFE256 fixtures passed');return
    rows=[row(*k,HORIZON) for k in itertools.product(SEEDS,WORLDS,DOSES,ARMS)]
    out=Path('life256-output')
    out.mkdir(exist_ok=True)
    s=summarize(rows,HORIZON)
    for name,obj in [('worlds',rows),('summary',s)]:
        (out/(name+'.json')).write_text(json.dumps(obj,separators=(',',':'),allow_nan=False)+'\n')
    print(s)
if __name__=='__main__':main()
