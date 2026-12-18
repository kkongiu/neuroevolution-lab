"""LIFE253: matched food geometry comparison, unchanged agent policies."""
import argparse,itertools,json,math,statistics as st
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch
from neuroevolution import bai_life252_intake_order as prior

SEEDS=range(293100,293112)
WORLDS=(54907,54917,54941)
ARMS=('native','local')
CAP=120.
SIM=prior.obs.sim
PACKET=SIM.food_pulse_sites

def measure(seed,world,arm,distributed,seconds=CAP):
    packets=[]
    def pulse(origin,sites,units,layout):
        assert units==5 and layout=='clustered'
        packet=PACKET(origin,sites,units,'distributed' if distributed else layout)
        packets.append(packet)
        assert len(packet)==5
        return packet
    with patch.object(SIM,'food_pulse_sites',pulse):
        r,z=prior.run_trial((seed,world,5,arm),seconds)
    n=r['supplied']//5
    assert r['supplied']==5*n and len(packets)==2*n and packets[:n]==packets[n:]
    packets=packets[:n]
    t=z['first']
    return (z|{'meal_events':z['meals']})|{k:r[k] for k in ('founders','pulses','records','meals','alive','energy','supplied','scheduled_food_units')}|dict(
        packets=packets,both_time=max(t.values())*prior.DT if z['both'] else seconds)

def interval(by):
    assert set(by)==set(SEEDS)
    v=[st.mean(by[s]) for s in SEEDS]
    m=st.mean(v);h=2.200985*st.stdev(v)/math.sqrt(len(v))
    return dict(mean=m,low=m-h,high=m+h,by_seed=v)

def contrasts(a,b):
    assert a['founders']==b['founders'] and a['pulses']==b['pulses']
    assert a['scheduled_food_units']==b['scheduled_food_units']
    return dict(time=a['both_time']-b['both_time'],meals=b['meals']-a['meals'],
                energy=b['energy']-a['energy'],both_live=int(b['alive']==2)-int(a['alive']==2))

def test():
    a,b=[measure(293999,WORLDS[0],'native',d) for d in (False,True)]
    contrasts(a,b)
    assert a['packets'] and all(len(set(p))==1 for p in a['packets'])
    assert b['packets'] and all(len(set(p))==4 for p in b['packets'])
    print('LIFE253 fixtures passed')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('test','run'))
    p.add_argument('--out',type=Path,default=Path('life253-output'))
    args=p.parse_args()
    if args.mode=='test':return test()
    rows=[];by=defaultdict(lambda:defaultdict(list))
    for s,w,a in itertools.product(SEEDS,WORLDS,ARMS):
        c,d=[measure(s,w,a,i) for i in (False,True)]
        eff=contrasts(c,d)
        for k,v in eff.items():by[k][s].append(v)
        rows.append(dict(seed=s,world=w,arm=a,clustered=c,distributed=d,effects=eff))
    assert len(rows)==72
    e={k:interval(g) for k,g in by.items()}
    for n,obj in [('worlds',rows),('summary',dict(pairs=len(rows),episodes=2*len(rows),effects=e,
          gate=e['time']['mean']>=5 and e['time']['low']>0 and e['meals']['low']>=-.25
          and e['energy']['low']>=-2 and e['both_live']['low']>=-.05,promotion=False))]:
        args.out.mkdir(exist_ok=True,parents=True)
        (args.out/(n+'.json')).write_text(json.dumps(obj,separators=(',',':'),allow_nan=False)+'\n')
    print((args.out/'summary.json').read_text())
if __name__=='__main__':main()
