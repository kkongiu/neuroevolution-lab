"""LIFE234: amplitude diagnostic in unchanged native simulation."""
import argparse,itertools,json,math,random,statistics as st
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch
from neuroevolution import bai_life222_feasibility as base

SPLITS={'fit':(range(274000,274012),(51907,52009)),
        'holdout':(range(274100,274112),(52103,52201))}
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
        amplitude=None
        if k in ANCHORS:
            raw,_=base.sim.enc.fields.odor(a.w,a.eye)
            amplitude=max(raw)
            assert math.isfinite(amplitude) and 0<=amplitude<=1
        samples[pid,k]=(a.w.body.energy,a.meals,amplitude)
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
            e,m,amplitude=x
            prev=samples[pid,k-10][1]
            end=samples.get((pid,k+20))
            if end is None:
                assert f['death'] is not None and f['death']<=k+20+1e-7
            nxt=f['meals'] if end is None else end[1]
            assert prev<=m<=nxt<=f['meals']
            windows.append(dict(seed=s,world=w,dose=d,t=k,id=pid,reserve=e,prev=prev,at=m,end=nxt,
                dead_before_end=end is None,amplitude=amplitude))
    return r,windows

def estimate(fit,test):
    cells=defaultdict(list)
    def key(r):return r['t'],int(r['reserve']//30),r['at']>r['prev']
    def event(r):return int(r['end']>r['at'])
    cut=st.median(r['amplitude'] for r in fit)
    for r in fit:cells[key(r)].append((r['amplitude']>cut,event(r)))
    prior=(sum(map(event,fit))+1)/(len(fit)+2)
    rng=random.Random(274234)
    forced={}
    for k,data in sorted(cells.items()):
        flags=[f for f,y in data];rng.shuffle(flags)
        forced[k]=list(zip(flags,(y for f,y in data),strict=True))
    result=[]
    for r in test:
        k=key(r);y=event(r);a=cells.get(k,[]);flag=r['amplitude']>cut
        p0=(sum(y for f,y in a)+8*prior)/(len(a)+8)
        supported=sum(f==flag for f,z in a)>=3 and sum(f!=flag for f,z in a)>=3
        def estimate_cell(data):
            if not supported:return p0
            b=[z for f,z in data if f==flag]
            return (sum(b)+8*p0)/(len(b)+8)
        p1=estimate_cell(a)
        pp=estimate_cell(forced.get(k,[]))
        result.append(r|dict(y=y,p0=p0,p1=p1,placebo=pp,high=flag,supported=supported,
            brier_gain=(p0-y)**2-(p1-y)**2,
            over_shuffled=(pp-y)**2-(p1-y)**2))
    return cut,result

def run(out):
    data={a:[] for a in SPLITS}; ledger=[]
    for part,(ss,ww) in SPLITS.items():
        for s,w,d in itertools.product(ss,ww,DOSES):
            r,win=trial(s,w,d)
            ledger.append({k:r[k] for k in ('seed','world','dose','seconds','records','meals','contacts')}|{'split':part})
            data[part].extend(win)
    assert len(ledger)==96
    cut,p=estimate(data['fit'],data['holdout'])
    def effect(k):
        vals=[st.mean(r[k] for r in p if r['seed']==s) for s in SPLITS['holdout'][0]]
        m=st.mean(vals);h=2.200985*st.stdev(vals)/math.sqrt(12)
        return dict(mean=m,low=m-h,high=m+h)
    normal=effect('brier_gain');shuffled=effect('over_shuffled')
    support=sum(r['supported'] for r in p)
    summary=dict(episodes=96,fit_windows=len(data['fit']),holdout_windows=len(p),fit_median=cut,
        supported_holdout=support,high_holdout=sum(r['high'] for r in p),events=sum(r['y'] for r in p),
        vs_baseline=normal,vs_shuffled=shuffled,
        signal=support>=.25*len(p) and normal['mean']>=.01 and normal['low']>0 and shuffled['low']>0,
        promotion=False)
    out.mkdir(parents=True,exist_ok=True)
    for k,v in [('summary',summary),('predictions',p),('fit',data['fit']),('worlds',ledger)]:
        (out/(k+'.json')).write_text(json.dumps(v,allow_nan=False))
    print(json.dumps(summary))

def test():
    args=(274990,51907,5)
    r,win=trial(*args)
    assert r==base.trial(*args,'native',END)
    assert win and all(0<=x['amplitude']<=1 for x in win)
    assert len(estimate(win,win)[1])==len(win)
    same=[x|{'amplitude':0.5} for x in win]
    assert all(v['p0']==v['p1']==v['placebo'] and not v['supported'] for v in estimate(same,same)[1])
    print('LIFE234 fixtures passed')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('test','run'))
    p.add_argument('out',nargs='?',default='life234-output')
    a=p.parse_args()
    test() if a.mode=='test' else run(Path(a.out))
