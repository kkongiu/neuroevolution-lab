"""LIFE239: passive paired planned-versus-applied command probe in the toy arena."""
import argparse,itertools,json,math,statistics as st
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch
from neuroevolution import bai_life222_feasibility as base
from neuroevolution import bai_life238_odometry as prior

SEEDS={'fit':range(279000,279012),'holdout':range(279100,279112)}
WORLDS={'fit':(53401,53419),'holdout':(53437,53461)}
NAMES=('planned_straight','planned_curve','applied_straight','applied_curve')
H=prior.H
L=prior.L

def trial(s,w,d,arm):
    states={};applied={};pending=None
    cls=base.BASE_AGENT
    original=cls.move_at
    ground=base.sim.aq.ground_model
    integrate=ground.ground_integrate
    def move(a,t,**kwargs):
        nonlocal pending
        k=round(t/H)
        if abs(k*H-t)<1e-8:
            body=a.w.body
            key=a.individual.individual_id,k
            assert key not in states
            states[key]=(body.x,body.y,body.heading,tuple(a.baseline))
            pending=(a.w,key)
        try:
            result=original(a,t,**kwargs)
            if pending is not None:assert pending[1] in applied
            return result
        finally:
            pending=None
    def physics(world,cmd,*args,**kwargs):
        if pending is not None and world is pending[0]:
            key=pending[1]
            assert key not in applied and all(math.isfinite(x) for x in cmd)
            applied[key]=tuple(cmd)
        return integrate(world,cmd,*args,**kwargs)
    with patch.object(cls,'move_at',move),patch.object(ground,'ground_integrate',physics):
        r=base.trial(s,w,d,arm,prior.HORIZON)
    assert states.keys()==applied.keys()
    rows=[]
    for p in r['records']:
        id=p['id']
        for k in range(50,450,50):
            if (id,k) not in states: continue
            if not all((id,i) in states for i in range(k,k+L+1)):
                rows.append(dict(id=id,tick=k,complete=False));continue
            u=[states[id,i] for i in range(k,k+L+1)]
            a,b=u[0],u[-1]
            truth=prior.rotate(b[0]-a[0],b[1]-a[1],a[2])
            rows.append(dict(id=id,tick=k,complete=True,planned=[z[3] for z in u[:-1]],
                applied=[applied[id,i] for i in range(k,k+L)],truth=truth))
    return r,rows

def cal(name,rows):
    channel,model=name.split('_')
    return prior.fit([dict(commands=r[channel],truth=r['truth']) for r in rows],
                     'straight' if model=='straight' else 'chronological')

def run(out):
    rows=[];by=defaultdict(list)
    for sp,seeds in SEEDS.items():
        for s,w,d in itertools.product(seeds,WORLDS[sp],prior.DOSES):
            both=[]
            for arm in prior.ARMS:
                r,windows=trial(s,w,d,arm);both.append((r['founders'],r['pulses']))
                rows.append(dict(split=sp,**{k:r[k] for k in ('seed','world','dose','arm','founders','pulses','records','meals','contacts','alive')},windows=windows))
                for u in windows:
                    if u['complete']:by[sp,arm].append((s,u))
            assert both[0]==both[1]
    fits={};eps=defaultdict(list);hold=[]
    for arm in prior.ARMS:
        fits[arm]={n:cal(n,[r for _,r in by['fit',arm]]) for n in NAMES}
        for seed,row in by['holdout',arm]:
            err={}
            for n,(g,amp) in fits[arm].items():
                x,y=prior.shape(row[n.split('_')[0]],g)
                err[n]=math.dist((amp*x,amp*y),row['truth'])
            row['error']=err;eps[seed].append(err);hold.append(row)
    stats={}
    for n in NAMES[:-1]:
        dif=[st.mean(e[n]-e[NAMES[-1]] for e in eps[s]) for s in SEEDS['holdout']]
        baseline=st.mean(st.mean(e[n] for e in eps[s]) for s in SEEDS['holdout'])
        m=st.mean(dif);h=2.200985*st.stdev(dif)/math.sqrt(12)
        stats[n]=dict(baseline=baseline,difference=[m,m-h,m+h],by_seed=dif)
    summary=dict(episodes=len(rows),fit=sum(len(by['fit',a]) for a in prior.ARMS),holdout=len(hold),
        incomplete=sum(not u['complete'] for r in rows for u in r['windows']),calibration=fits,comparisons=stats,
        changed_commands_holdout=sum(a!=b for r in hold for a,b in zip(r['planned'],r['applied'],strict=True)),
        gate=all(v['difference'][0]>=.1*v['baseline'] and v['difference'][1]>0 for v in stats.values()),
        promotion=False)
    assert len(rows)==192
    out.mkdir(exist_ok=True,parents=True)
    for name,obj in [('worlds',rows),('summary',summary)]:
        (out/(name+'.json')).write_text(json.dumps(obj,allow_nan=False,separators=(',',':')))
    print(json.dumps(summary))

def test():
    for arm in prior.ARMS:
        k=(279999,53401,5,arm)
        r,rr=trial(*k)
        assert base.trial(*k,prior.HORIZON)==r and rr
        assert all(len(u['planned'])==len(u['applied'])==20 for u in rr if u['complete'])
        assert any(p!=a for u in rr if u['complete'] for p,a in zip(u['planned'],u['applied']))
    print('LIFE239 fixtures passed')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('test','run'))
    p.add_argument('out',nargs='?',default='life239-output')
    a=p.parse_args()
    test() if a.mode=='test' else run(Path(a.out))
