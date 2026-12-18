"""LIFE240: velocity/yaw feedback as a passive in-simulator diagnostic."""
import argparse,itertools,json,math,statistics as st
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch
from neuroevolution import bai_life222_feasibility as base
from neuroevolution import bai_life238_odometry as prior

SEEDS=range(280000,280012)
WORLDS=(53603,53641)
LENS=(4,12)
NAMES=('speed_only','quantized','raw')
H=.2
END=100

def integrate(seq,name):
    x=y=h=0.
    for v,w in seq:
        if name!='raw':
            v=.02*round(v/.02)
            w=.15*round(w/.15) if name=='quantized' else 0.
        da=H*w
        x+=H*v*math.cos(h+da/2)
        y+=H*v*math.sin(h+da/2)
        h+=da
    return x,y

def trial(s,w,d,arm):
    states={}
    cls=base.BASE_AGENT
    original=cls.move_at
    def move(a,t,**kwargs):
        k=round(t/H)
        if abs(k*H-t)<1e-8:
            b=a.w.body
            z=(b.x,b.y,b.heading,b.speed,b.turn)
            assert all(math.isfinite(x) for x in z)
            states[a.individual.individual_id,k]=z
        return original(a,t,**kwargs)
    with patch.object(cls,'move_at',move):
        r=base.trial(s,w,d,arm,END)
    rows=[]
    for p in r['records']:
        id=p['id']
        for k in (50,150,250,350):
            if (id,k) not in states: continue
            for sec in LENS:
                l=round(sec/H)
                if not all((id,i) in states for i in range(k,k+l+1)):
                    rows.append(dict(id=id,tick=k,seconds=sec,complete=False));continue
                q=[states[id,i] for i in range(k,k+l+1)]
                a,b=q[0],q[-1]
                target=prior.rotate(b[0]-a[0],b[1]-a[1],a[2])
                v=[z[3:] for z in q[:-1]]
                err={n:math.dist(integrate(v,n),target) for n in NAMES}
                rows.append(dict(id=id,tick=k,seconds=sec,complete=True,rates=v,truth=target,error=err))
    return r,rows

def summarize(rows):
    by=defaultdict(list)
    for r in rows:
        for u in r['windows']:
            if u['complete']:
                by[u['seconds'],r['seed']].append(u)
    stats={}
    for sec in LENS:
        e=[u['error'] for seed in SEEDS for u in by[sec,seed]]
        delta=[st.mean(u['error']['speed_only']-u['error']['quantized'] for u in by[sec,seed]) for seed in SEEDS]
        baseline=st.mean(st.mean(u['error']['speed_only'] for u in by[sec,seed]) for seed in SEEDS)
        m=st.mean(delta);h=2.200985*st.stdev(delta)/math.sqrt(12)
        sorted_err=sorted(u['quantized'] for u in e)
        stats[str(sec)]=dict(n=len(e),baseline=baseline,improvement=[m,m-h,m+h],by_seed=delta,
            quantized_p90=sorted_err[math.ceil(.90*len(e))-1],raw_error=st.mean(u['raw'] for u in e))
    return dict(episodes=len(rows),incomplete=sum(not u['complete'] for r in rows for u in r['windows']),
        outcomes=stats,gate=all(v['improvement'][0]>=.2*v['baseline'] and v['improvement'][1]>0 for v in stats.values()) and stats['12']['quantized_p90']<=.30,promotion=False)

def run(out):
    rows=[]
    for s,w,d in itertools.product(SEEDS,WORLDS,prior.DOSES):
        matched=[]
        for arm in prior.ARMS:
            r,windows=trial(s,w,d,arm)
            matched.append((r['founders'],r['pulses']))
            rows.append({k:r[k] for k in ('seed','world','dose','arm','founders','pulses','records','meals','contacts','alive')}|dict(windows=windows))
        assert matched[0]==matched[1]
    assert len(rows)==96
    out.mkdir(exist_ok=True,parents=True)
    for name,obj in [('worlds',rows),('summary',summarize(rows))]:
        (out/(name+'.json')).write_text(json.dumps(obj,allow_nan=False,separators=(',',':')))
    print((out/'summary.json').read_text())

def test():
    assert integrate([(.1,0.)]*20,'speed_only')[0]>.399
    assert integrate([(.1,1.)]*20,'quantized')[1]>0.
    assert integrate([(.1,-1.)]*20,'quantized')[1]<0.
    for arm in prior.ARMS:
        a=(280999,53603,5,arm)
        r,rr=trial(*a)
        assert base.trial(*a,END)==r and rr
        assert all(len(u['rates'])==round(u['seconds']/H) for u in rr if u['complete'])
    print('LIFE240 fixtures passed')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('test','run'))
    p.add_argument('out',nargs='?',default='life240-output')
    a=p.parse_args()
    test() if a.mode=='test' else run(Path(a.out))
