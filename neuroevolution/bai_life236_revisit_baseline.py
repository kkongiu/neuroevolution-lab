"""LIFE236: observed spatial revisits without changes to either frozen controller."""
import argparse,itertools,json,math,statistics as st
from pathlib import Path
from unittest.mock import patch
from neuroevolution import bai_life222_feasibility as base

SEEDS=range(276000,276012)
WORLDS=(52709,52813)
DOSES=(5,12)
ARMS=('native','local')
END=180
WINDOW=20
SIZES=(1.,.5)

def segments(path,size):
    last={}
    result=[]
    prev=None
    for t,pos in path:
        cell=tuple(math.floor(v/size) for v in pos)
        if prev is not None:
            pt,pp,pc=prev
            if t==pt+1:
                distance=math.dist(pos,pp)
                gap=t-last[cell] if cell in last else None
                reentry=cell!=pc and gap is not None and 2<=gap<=20
                result.append((t,distance,reentry))
        last[cell]=t
        prev=t,pos,cell
    return result

def trial(s,w,d,arm):
    meals={}
    cls=base.BASE_AGENT
    original=cls.decide
    def decide(a,food,snapshot,t,mode):
        original(a,food,snapshot,t,mode)
        k=round(t)
        if k%WINDOW==0 and abs(k-t)<1e-7:
            meals[a.individual.individual_id,k]=a.meals
    with patch.object(cls,'decide',decide):
        r=base.trial(s,w,d,arm,END)
    data=[]
    for f in r['records']:
        pid=f['id']
        initial=next(x for x in r['founders'] if x[0]==pid)
        path=[(0,initial[2:4])]+[(round(v['time']),v['positions'][pid])
            for v in r['trace'] if pid in v['positions'] and abs(v['time']-round(v['time']))<1e-7]
        starts=[t for t in range(0,END,WINDOW) if (pid,t) in meals]
        counts={}
        for t in starts:
            after=meals.get((pid,t+WINDOW),f['meals'])
            assert after>=meals[pid,t]
            if (pid,t+WINDOW) not in meals and t+WINDOW<END:
                assert f['death'] is not None and f['death']<=t+WINDOW+1e-7
            counts[t]=after-meals[pid,t]
        dd={}
        for size in SIZES:
            seg=segments(path,size)
            q=[(t,x,repeat) for t,x,repeat in seg if (t-1)//WINDOW*WINDOW in counts]
            no=[(t,x,repeat) for t,x,repeat in q if counts[(t-1)//WINDOW*WINDOW]==0]
            dd[str(size)]=dict(total=math.fsum(x for t,x,m in q),
                repeat=math.fsum(x for t,x,m in q if m),
                no_meal=math.fsum(x for t,x,m in no),
                repeat_no_meal=math.fsum(x for t,x,m in no if m),
                steps=len(q),reentries=sum(m for t,x,m in q))
        data.append(dict(id=pid,path=path,windows=counts,metrics=dd))
    return r,data

def metrics(r,founders):
    main=[f['metrics']['1.0'] for f in founders]
    m={k:math.fsum(x[k] for x in main) for k in main[0]}
    fine=[f['metrics']['0.5'] for f in founders]
    m.update(fine_repeat=math.fsum(x['repeat'] for x in fine),
        fine_no_meal_repeat=math.fsum(x['repeat_no_meal'] for x in fine))
    return m|dict(net=r['gain']-r['cost'],meals=r['meals'],both=int(r['alive']==2),contacts=r['contacts'])

def run(out):
    rows=[];pairs=[]
    for s,w,d in itertools.product(SEEDS,WORLDS,DOSES):
        tmp={}
        for arm in ARMS:
            r,f=trial(s,w,d,arm)
            tmp[arm]=(r,metrics(r,f))
            rows.append({k:r[k] for k in ('seed','world','dose','arm','seconds','alive','founders','pulses','records')}|
                dict(spatial=f,metrics=tmp[arm][1]))
        (a,ma),(b,mb)=[tmp[x] for x in ARMS]
        assert a['founders']==b['founders'] and a['pulses']==b['pulses']
        pairs.append(dict(seed=s,world=w,dose=d,**{k:mb[k]-ma[k] for k in ma}))
    assert len(rows)==96 and len(pairs)==48
    arm_totals={a:{k:math.fsum(x['metrics'][k] for x in rows if x['arm']==a)
                    for k in rows[0]['metrics']} for a in ARMS}
    intervals={}
    for k in ('total','repeat','repeat_no_meal','fine_no_meal_repeat','net','meals','both','contacts'):
        v=[st.mean(p[k] for p in pairs if p['seed']==s) for s in SEEDS]
        m=st.mean(v);h=2.200985*st.stdev(v)/math.sqrt(len(v))
        intervals[k]=[m,m-h,m+h]
    summary=dict(episodes=96,arm_totals=arm_totals,paired_delta_mean_ci=intervals,promotion=False)
    out.mkdir(parents=True,exist_ok=True)
    for k,v in [('summary',summary),('paired',pairs),('worlds',rows)]:
        (out/(k+'.json')).write_text(json.dumps(v,allow_nan=False,separators=(',',':')))
    print(json.dumps(summary))

def test():
    z=segments([(0,(.2,.2)),(1,(.4,.2)),(2,(1.2,.2)),(3,(.3,.2)),(4,(.4,.2))],1.)
    assert [r[2] for r in z]==[False,False,True,False]
    for arm in ARMS:
        a=(276990,52709,5,arm)
        r,f=trial(*a)
        assert r==base.trial(*a,END)
        for x in f:
            assert sum(x['windows'].values())==next(y['meals'] for y in r['records'] if y['id']==x['id'])
            for m in x['metrics'].values():assert 0<=m['repeat_no_meal']<=m['repeat']<=m['total']
    print('LIFE236 fixtures passed')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('test','run'))
    p.add_argument('out',nargs='?',default='life236-output')
    a=p.parse_args()
    test() if a.mode=='test' else run(Path(a.out))
