"""LIFE254: three-arm comparison of clustered, split and distributed replenishment."""
import argparse,itertools,json,math,statistics as st
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch
from neuroevolution import bai_life253_food_geometry as prior

SEEDS=range(294100,294116)
WORLDS=(55001,55021,55049)
ARMS=('native','local')

def two_sites(origin,sites,units,layout):
    assert units==5 and layout=='clustered' and len(sites)==4 and origin in sites
    other=sites[(sites.index(origin)+2)%4]
    return (origin,)*3+(other,)*2

def measure(seed,world,arm):
    c=prior.measure(seed,world,arm,False)
    d=prior.measure(seed,world,arm,True)
    with patch.object(prior,'PACKET',two_sites):
        m=prior.measure(seed,world,arm,False)
    for pkt in m['packets']:
        assert len(set(pkt))==2 and pkt[:3]==(pkt[0],)*3 and pkt[3]==pkt[4]
    return c,m,d

def interval(by):
    assert set(by)==set(SEEDS)
    v=[st.mean(by[s]) for s in SEEDS]
    m=st.mean(v);h=2.13145*st.stdev(v)/math.sqrt(len(v))
    return dict(mean=m,low=m-h,high=m+h,by_seed=v)

def test():
    c,m,d=measure(294999,WORLDS[0],'native')
    for b in (m,d):prior.contrasts(c,b)
    assert c['packets'] and m['packets'] and d['packets']
    assert [len(set(x['packets'][0])) for x in (c,m,d)]==[1,2,4]
    print('LIFE254 fixtures passed')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('run','test'))
    p.add_argument('--out',type=Path,default=Path('life254-output'))
    args=p.parse_args()
    if args.mode=='test':return test()
    rows=[];by=defaultdict(lambda:defaultdict(list))
    for s,w,a in itertools.product(SEEDS,WORLDS,ARMS):
        c,m,d=measure(s,w,a)
        for label,x,y in [('split_vs_cluster',c,m),('distributed_vs_cluster',c,d),('split_vs_distributed',d,m)]:
            for k,v in prior.contrasts(x,y).items():by[label,k][s].append(v)
        rows.append(dict(seed=s,world=w,arm=a,clustered=c,split=m,distributed=d))
    assert len(rows)==96
    e={label:{k:interval(g) for (a,k),g in by.items() if a==label} for label in ('split_vs_cluster','distributed_vs_cluster','split_vs_distributed')}
    x=e['split_vs_cluster']
    gate=x['time']['mean']>=5 and x['time']['low']>0 and x['meals']['low']>=-.25 and x['energy']['low']>=-2 and x['both_live']['low']>=-.05
    args.out.mkdir(exist_ok=True,parents=True)
    for n,obj in [('worlds',rows),('summary',dict(triples=len(rows),episodes=3*len(rows),effects=e,gate=gate,promotion=False))]:
        (args.out/(n+'.json')).write_text(json.dumps(obj,separators=(',',':'),allow_nan=False)+'\n')
    print((args.out/'summary.json').read_text())
if __name__=='__main__':main()
