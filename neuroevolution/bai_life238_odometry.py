"""LIFE238: passive, command-only odometry in a toy simulation."""
import argparse,itertools,json,math,statistics as st
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch
from neuroevolution import bai_life222_feasibility as base

SEEDS={'fit':range(278000,278012),'holdout':range(278100,278112)}
WORLDS={'fit':(53201,53231),'holdout':(53267,53281)}
ARMS=('native','local')
DOSES=(5,12)
HORIZON=100
H=.2
L=20
GRID=(.5,1.,1.5,2.,3.,4.)

def shape(cmd,omega):
    heading=0.
    x=y=0.
    for f,q in cmd:
        d=H/(1+math.exp(-1.6*f))
        ang=H*omega*math.tanh(1.6*q)
        x+=d*math.cos(heading+ang/2)
        y+=d*math.sin(heading+ang/2)
        heading+=ang
    return x,y

def rotate(dx,dy,angle):
    return dx*math.cos(angle)+dy*math.sin(angle),-dx*math.sin(angle)+dy*math.cos(angle)

def trial(s,w,d,arm):
    states={}
    cls=base.BASE_AGENT
    original=cls.move_at
    def move(a,t,**kwargs):
        k=round(t/H)
        if abs(k*H-t)<1e-8:
            body=a.w.body
            z=(body.x,body.y,body.heading,tuple(a.baseline))
            states[a.individual.individual_id,k]=z
        return original(a,t,**kwargs)
    with patch.object(cls,'move_at',move):
        r=base.trial(s,w,d,arm,HORIZON)
    rows=[]
    for p in r['records']:
        id=p['id']
        for k in range(50,450,50):
            if (id,k) not in states: continue
            if not all((id,i) in states for i in range(k,k+L+1)):
                rows.append(dict(id=id,tick=k,complete=False));continue
            u=[states[id,i] for i in range(k,k+L+1)]
            a,b=u[0],u[-1]
            truth=rotate(b[0]-a[0],b[1]-a[1],a[2])
            rows.append(dict(id=id,tick=k,complete=True,commands=[z[3] for z in u[:-1]],truth=truth))
    return r,rows

def vector(row,name,g):
    seq=row['commands']
    if name=='reversed':seq=list(reversed(seq))
    return shape(seq,g)

def fit(rows,name):
    best=None
    for g in (0.,) if name=='straight' else GRID:
        vv=[vector(r,name,g) for r in rows]
        yy=[r['truth'] for r in rows]
        den=math.fsum(x*x+y*y for x,y in vv)
        amp=max(0.,math.fsum(a*x+b*y for (a,b),(x,y) in zip(vv,yy))/den)
        err=math.fsum((amp*x-a)**2+(amp*y-b)**2 for (x,y),(a,b) in zip(vv,yy))/len(rows)
        candidate=(err,g,amp)
        if best is None or candidate<best:best=candidate
    return best[1:]

def run(out):
    rows=[];by=defaultdict(list)
    for sp,seeds in SEEDS.items():
        for s,w,d in itertools.product(seeds,WORLDS[sp],DOSES):
            both=[]
            for arm in ARMS:
                r,windows=trial(s,w,d,arm);both.append((r['founders'],r['pulses']))
                rows.append(dict(split=sp,**{k:r[k] for k in ('seed','world','dose','arm','founders','pulses','records','meals','contacts','alive')},windows=windows))
                for u in windows:
                    if u['complete']:by[sp,arm].append((s,u))
            assert both[0]==both[1]
    fits={};hold=[];eps=defaultdict(list)
    names=('straight','reversed','chronological')
    for arm in ARMS:
        fits[arm]={n:fit([r for _,r in by['fit',arm]],n) for n in names}
        for seed,row in by['holdout',arm]:
            err={}
            for n,(g,amp) in fits[arm].items():
                x,y=vector(row,n,g)
                err[n]=math.dist((amp*x,amp*y),row['truth'])
            row['error']=err;hold.append(row);eps[seed].append(err)
    stats={}
    for n in names[:2]:
        dif=[st.mean(e[n]-e['chronological'] for e in eps[s]) for s in SEEDS['holdout']]
        baseline=st.mean(st.mean(e[n] for e in eps[s]) for s in SEEDS['holdout'])
        m=st.mean(dif);h=2.200985*st.stdev(dif)/math.sqrt(12)
        stats[n]=dict(baseline=baseline,difference=[m,m-h,m+h],by_seed=dif)
    summary=dict(episodes=len(rows),fit=sum(len(by['fit',a]) for a in ARMS),holdout=len(hold),
        incomplete=sum(not u['complete'] for r in rows for u in r['windows']),calibration=fits,comparisons=stats,
        gate=all(v['difference'][0]>=.1*v['baseline'] and v['difference'][1]>0 for v in stats.values()),
        promotion=False)
    assert len(rows)==192
    out.mkdir(exist_ok=True,parents=True)
    for name,obj in [('worlds',rows),('summary',summary)]:
        (out/(name+'.json')).write_text(json.dumps(obj,allow_nan=False,separators=(',',':')))
    print(json.dumps(summary))

def test():
    assert rotate(0.,1.,math.pi/2)[0]>.999
    assert shape([(1,0)]*20,2.)[1]==0
    assert shape([(1,.5)]*20,2.)!=shape([(1,-.5)]*20,2.)
    dataset=[dict(commands=[(f,q)]*20,truth=shape([(f,q)]*20,2.)) for f,q in ((.1,.4),(.7,-.6))]
    assert fit(dataset,'chronological')==(2.,1.)
    for arm in ARMS:
        k=(278999,53201,5,arm)
        r,rr=trial(*k)
        assert base.trial(*k,HORIZON)==r and rr and all(len(u['commands'])==20 for u in rr if u['complete'])
    print('LIFE238 fixtures passed')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('test','run'))
    p.add_argument('out',nargs='?',default='life238-output')
    a=p.parse_args()
    test() if a.mode=='test' else run(Path(a.out))
