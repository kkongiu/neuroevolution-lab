"""LIFE252: passive timing of early food sharing in the unchanged paired simulation."""
import argparse, itertools, json, math, statistics as st
from collections import defaultdict
from pathlib import Path
from neuroevolution import bai_life223_contact_audit as obs

SEEDS=range(292100,292112)
WORLDS=(54803,54829,54851)
DOSES=(3,9)
ARMS=('native','local')
DT=obs.sim.DT

def early(trace):
    # Ties in the first two positions are ambiguous, including a tie at the third.
    meals=sorted((r[0],r[1]) for r in trace if r[11])
    a,b=(sum(i==who for _,i in meals) for who in ('A-0','A-1'))
    n=a+b
    assert n==len(meals)
    ok=n>=2 and meals[0][0]<meals[1][0] and (n==2 or meals[1][0]<meals[2][0])
    same=int(meals[0][1]==meals[1][1]) if ok else None
    expected=(a*(a-1)+b*(b-1))/(n*(n-1)) if ok else None
    first={i:min((k for k,j in meals if j==i),default=None) for i in ('A-0','A-1')}
    delay=abs(first['A-0']-first['A-1'])*DT if a and b else None
    return dict(meals=meals,first=first,same=same,expected=expected,delay_seconds=delay,both=bool(a and b))

def run_trial(key,seconds=120):
    ledger,trace=obs.observe(key,seconds=seconds)
    row=early(trace)
    assert len(row['meals'])==ledger['meals']
    return ledger,row

def summary(rows):
    groups=defaultdict(list)
    for r in rows:
        if r['same'] is not None:groups[r['seed']].append(r['same']-r['expected'])
    enough=len(groups)==12 and sum(len(g) for g in groups.values())>=96
    v=[st.mean(g) for _,g in sorted(groups.items())]
    e=st.mean(v) if v else None
    h=2.200985*st.stdev(v)/math.sqrt(12) if len(v)==12 else None
    low,high=(e-h,e+h) if h is not None else (None,None)
    cells={}
    for d,a in itertools.product(DOSES,ARMS):
        g=[r for r in rows if (r['dose'],r['arm'])==(d,a)]
        sup=[r for r in g if r['same'] is not None]
        times=[r['delay_seconds'] for r in g if r['both']]
        cells[f'{d}/{a}']=dict(episodes=len(g),supported=len(sup),same=sum(r['same'] for r in sup),
                               both=len(times),median_delay_if_both=st.median(times) if times else None)
    # Positive signal only for early concentration beyond final totals.
    return dict(episodes=len(rows),seeds=len(groups),supported=sum(len(g) for g in groups.values()),
                effect=e,low=low,high=high,cells=cells,
                gate=bool(enough and e>=.08 and low>0 and min(c['supported'] for c in cells.values())>=16),
                promotion=False)

def test():
    trace=lambda *ls:[[k,i]+[0]*9+[1] for k,i in ls]
    a,b='A-0','A-1'
    r=early(trace((1,a),(3,a),(6,b)))
    assert r['same']==1 and r['expected']==1/3 and r['both']
    assert early(trace((1,a),(1,b)))['same'] is None
    assert early(trace((1,a),(3,b),(3,a)))['same'] is None
    assert early(trace((1,a),(2,a)))['expected']==1
    assert early([])['delay_seconds'] is None
    run_trial((292999,WORLDS[0],9,'native'),24)
    print('LIFE252 fixtures passed')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('run','test'))
    p.add_argument('--out',type=Path,default=Path('life252-output'))
    args=p.parse_args()
    if args.mode=='test':
        test()
        return
    rows=[]
    for s,w,d in itertools.product(SEEDS,WORLDS,DOSES):
        matched=[]
        for a in ARMS:
            r,z=run_trial((s,w,d,a))
            matched.append((r['founders'],r['pulses']))
            rows.append(z|{k:r[k] for k in ('seed','world','dose','arm','founders','pulses','records','alive','contacts')})
        assert matched[0]==matched[1]
    assert len(rows)==144
    args.out.mkdir(exist_ok=True,parents=True)
    for n,obj in [('worlds',rows),('summary',summary(rows))]:
        (args.out/(n+'.json')).write_text(json.dumps(obj,separators=(',',':'),allow_nan=False)+'\n')
    print((args.out/'summary.json').read_text())
if __name__=='__main__':
    main()
