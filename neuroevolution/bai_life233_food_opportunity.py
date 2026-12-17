"""LIFE233: prospective local-cue diagnostic in unchanged native simulation."""
import argparse,itertools,json,math,statistics as st
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch
from neuroevolution import bai_life222_feasibility as base

SPLITS={'fit':(range(273000,273008),(51503,51607)),
        'holdout':(range(273100,273108),(51713,51803))}
ANCHORS=(20,45,70)
RECORD_TIMES=frozenset(t+d for t in ANCHORS for d in (-10,0,20))
DOSES=(5,12)
END=100

def trial(s,w,d):
    samples={}
    cls=base.BASE_AGENT
    original=cls.decide
    def decide(a,food,snapshot,t,mode):
        original(a,food,snapshot,t,mode)
        k=round(t)
        if k not in RECORD_TIMES or abs(t-k)>1e-7:return
        pid=a.individual.individual_id
        sector=None
        if k in ANCHORS:
            _,odor=base.sim.enc.fields.odor(a.w,a.eye)
            total=sum(abs(v) for v in odor)
            forward=sum(v*math.cos(h) for v,h in zip(odor,a.eye.centers))
            sector='none' if total<=1e-9 else 'front' if forward>=.35*total else 'other'
        samples[pid,k]=(a.w.body.energy,a.meals,sector)
    with patch.object(cls,'decide',decide):
        r=base.trial(s,w,d,'native',END)
    windows=[]
    for f in r['records']:
        pid=f['id']
        for k in ANCHORS:
            x=samples.get((pid,k))
            if x is None:
                assert f['death'] is not None and f['death']<=k+1e-7
                continue
            e,m,sector=x
            prev=samples[pid,k-10][1]
            end=samples.get((pid,k+20))
            if end is None:
                assert f['death'] is not None and f['death']<=k+20+1e-7
            nxt=f['meals'] if end is None else end[1]
            assert prev<=m<=nxt<=f['meals']
            windows.append(dict(seed=s,world=w,dose=d,t=k,id=pid,reserve=e,prev=prev,at=m,end=nxt,
                dead_before_end=end is None,sector=sector))
    return r,windows

def estimate(fit,test):
    normal,feature=defaultdict(list),defaultdict(list)
    def key(r):return r['t'],int(r['reserve']//30),r['at']>r['prev']
    def event(r):return int(r['end']>r['at'])
    for r in fit:
        k=key(r); y=event(r);normal[k].append(y);feature[k+(r['sector'],)].append(y)
    prior=(sum(map(event,fit))+1)/(len(fit)+2)
    result=[]
    for r in test:
        k=key(r);y=event(r);a=normal[k];b=feature[k+(r['sector'],)]
        p0=(sum(a)+8*prior)/(len(a)+8);p1=(sum(b)+8*p0)/(len(b)+8)
        result.append(r|dict(y=y,p0=p0,p1=p1,brier_gain=(p0-y)**2-(p1-y)**2))
    return result

def run(out):
    data={a:[] for a in SPLITS}; ledger=[]
    for part,(ss,ww) in SPLITS.items():
        for s,w,d in itertools.product(ss,ww,DOSES):
            r,win=trial(s,w,d)
            ledger.append({k:r[k] for k in ('seed','world','dose','seconds','records','meals','contacts')}|{'split':part})
            data[part].extend(win)
    assert len(ledger)==64
    p=estimate(data['fit'],data['holdout'])
    vals=[st.mean(r['brier_gain'] for r in p if r['seed']==s) for s in SPLITS['holdout'][0]]
    m=st.mean(vals);h=2.364624*st.stdev(vals)/math.sqrt(8)
    cells={}
    for sector in ('none','front','other'):
        q=[r for r in p if r['sector']==sector]
        cells[sector]=dict(windows=len(q),events=sum(r['y'] for r in q))
    summary=dict(episodes=64,fit_windows=len(data['fit']),holdout_windows=len(p),sectors=cells,
        mean_brier_gain=m,interval95=[m-h,m+h],signal=m>=.01 and m-h>0,promotion=False)
    out.mkdir(parents=True,exist_ok=True)
    for k,v in [('summary',summary),('predictions',p),('fit',data['fit']),('worlds',ledger)]:
        (out/(k+'.json')).write_text(json.dumps(v,allow_nan=False))
    print(json.dumps(summary))

def test():
    args=(273990,51503,5)
    r,win=trial(*args)
    assert r==base.trial(*args,'native',END)
    assert win and all(x['sector'] in ('none','front','other') for x in win)
    assert len(estimate(win,win))==len(win)
    print('LIFE233 fixtures passed')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('test','run'))
    p.add_argument('out',nargs='?',default='life233-output')
    a=p.parse_args()
    test() if a.mode=='test' else run(Path(a.out))
