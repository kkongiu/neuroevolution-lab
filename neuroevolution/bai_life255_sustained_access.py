"""LIFE255: late access after an early split in the simulated food supply."""
import argparse,itertools,json,math,statistics as st
from collections import Counter,defaultdict
from pathlib import Path
from unittest.mock import patch
from neuroevolution import bai_life254_two_sites as layout
prior=layout.prior
SEEDS=range(295100,295112)
WORLDS=(55103,55123,55163)
ARMS=('native','local')

def outcome(r):
    n=Counter(i for t,i in r['meal_events'] if 120<=t*prior.prior.DT<240)
    return dict(late_min=min(n['A-0'],n['A-1']),late_both=int(min(n['A-0'],n['A-1'])>0),
                total_meals=r['meals'],energy=r['energy'],both_live=int(r['alive']==2))

def trial(s,w,a,sec=240):
    c=prior.measure(s,w,a,False,sec)
    with patch.object(prior,'PACKET',layout.two_sites):
        b=prior.measure(s,w,a,False,sec)
    assert c['founders']==b['founders'] and c['pulses']==b['pulses']
    assert c['scheduled_food_units']==b['scheduled_food_units']
    x,y=outcome(c),outcome(b)
    return dict(seed=s,world=w,arm=a,cluster=c,split=b,base=x,test=y,delta={k:y[k]-x[k] for k in x})

def test():
    r=dict(meal_events=[(2399,'A-0'),(2400,'A-0'),(4799,'A-1'),(4800,'A-0')],
           meals=4,energy=40,alive=2)
    assert outcome(r)['late_min']==1 and outcome(r)['late_both']==1
    v=trial(295999,WORLDS[0],'native',120)
    assert v['cluster']['packets'] and v['split']['packets']
    assert len(set(v['cluster']['packets'][0]))==1 and len(set(v['split']['packets'][0]))==2
    print('LIFE255 fixtures passed')

def interval(g):
    assert set(g)==set(SEEDS)
    v=[st.mean(g[s]) for s in SEEDS]
    m=st.mean(v);h=2.200985*st.stdev(v)/math.sqrt(len(v))
    return dict(mean=m,low=m-h,high=m+h,by_seed=v)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('test','run'))
    p.add_argument('--out',type=Path,default=Path('life255-output'))
    args=p.parse_args()
    if args.mode=='test':return test()
    q=[];by=defaultdict(lambda:defaultdict(list))
    for s,w,a in itertools.product(SEEDS,WORLDS,ARMS):
        r=trial(s,w,a);q.append(r)
        for k,v in r['delta'].items():by[k][s].append(v)
    assert len(q)==72
    e={k:interval(g) for k,g in by.items()}
    gate=e['late_min']['mean']>=.5 and e['late_min']['low']>0 and e['total_meals']['low']>=-.25 and e['energy']['low']>=-2 and e['both_live']['low']>=-.05
    args.out.mkdir(exist_ok=True,parents=True)
    for n,obj in [('worlds',q),('summary',dict(pairs=len(q),episodes=2*len(q),effects=e,gate=gate,promotion=False))]:
        (args.out/(n+'.json')).write_text(json.dumps(obj,separators=(',',':'),allow_nan=False)+'\n')
    print((args.out/'summary.json').read_text())
if __name__=='__main__':main()
