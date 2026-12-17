"""LIFE231: prospective evaluation of reserve-trend information, no control change."""
import argparse,itertools,json,math,statistics as st
from collections import defaultdict
from pathlib import Path
from neuroevolution import bai_life222_feasibility as base

SPLITS={'fit':(range(271000,271008),(51131,51151)),
        'holdout':(range(271100,271108),(51203,51217))}
DOSES=(5,12)
ARMS=('native','local')
END=120
ANCHORS=(20,50,80)
T95=2.364624

def extract(r):
    trace={round(x['time']):x['energy'] for x in r['trace'] if abs(x['time']-round(x['time']))<1e-6}
    out=[]
    for p in r['records']:
        pid=p['id']; death=p['death']
        for t in ANCHORS:
            if death is not None and death<=t: continue
            e=trace[t][pid]; old=trace[t-10][pid]
            future=t+30
            y=int(death is not None and death<=future)
            if not y:
                y=int(trace[future][pid] <= e-10)
            out.append(dict(seed=r['seed'],world=r['world'],dose=r['dose'],arm=r['arm'],
                founder=pid,t=t,reserve=e,trend=e-old,y=y))
    return out

def predict(fit,test):
    normal,trend=defaultdict(list),defaultdict(list)
    def key(r):
        return r['arm'],r['t'],int(r['reserve']//20)
    def band(r):
        return -1 if r['trend'] < -3 else 1 if r['trend'] > 3 else 0
    for r in fit:
        k=key(r);normal[k].append(r['y']);trend[k+(band(r),)].append(r['y'])
    pop=(sum(r['y'] for r in fit)+1)/(len(fit)+2)
    result=[]
    for r in test:
        k=key(r);n=normal[k];v=trend[k+(band(r),)]
        p0=(sum(n)+8*pop)/(len(n)+8)
        p1=(sum(v)+8*p0)/(len(v)+8)
        result.append(r|{'p_reserve':p0,'p_trend':p1,
            'brier_gain':(p0-r['y'])**2-(p1-r['y'])**2})
    return result

def summarize(rows):
    means=[st.mean(r['brier_gain'] for r in rows if r['seed']==s) for s in SPLITS['holdout'][0]]
    m=st.mean(means);h=T95*st.stdev(means)/math.sqrt(len(means))
    groups={}
    for arm,w,d in itertools.product(ARMS,SPLITS['holdout'][1],DOSES):
        sub=[r for r in rows if (r['arm'],r['world'],r['dose'])==(arm,w,d)]
        groups[f'{arm}/{w}/{d}']={'n':len(sub),'events':sum(r['y'] for r in sub),
            'gain':st.mean(r['brier_gain'] for r in sub) if sub else None}
    return {'eligible_holdout_windows':len(rows),'holdout_events':sum(r['y'] for r in rows),
        'mean_brier_gain':m,'interval95':[m-h,m+h], 'by_cell':groups,
        'signal':m>=.01 and m-h>0,'promotion':False}

def run(out):
    data={k:[] for k in SPLITS}
    worlds=[]
    for split,(ss,ww) in SPLITS.items():
        for s,w,d in itertools.product(ss,ww,DOSES):
            trials=[base.trial(s,w,d,a,END) for a in ARMS]
            assert trials[0]['pulses']==trials[1]['pulses'] and trials[0]['founders']==trials[1]['founders']
            for r in trials:
                windows=extract(r)
                data[split].extend(windows)
                worlds.append({'split':split,**{k:r[k] for k in (
                    'seed','world','dose','arm','seconds','alive','contacts','records')},'windows':windows})
    assert len(worlds)==128
    p=predict(data['fit'],data['holdout']); summary=summarize(p)|{'episodes':len(worlds),'fit_windows':len(data['fit'])}
    out.mkdir(parents=True,exist_ok=True)
    for k,v in [('summary',summary),('predictions',p),('worlds',worlds)]:
        (out/(k+'.json')).write_text(json.dumps(v,allow_nan=False))
    print(json.dumps(summary))

def test():
    r=base.trial(271990,51131,5,'native',END)
    x=extract(r);assert x and all(v['t'] in ANCHORS and v['y'] in (0,1) for v in x)
    p=predict(x,x)
    assert len(p)==len(x) and all(0<=v[k]<=1 for v in p for k in ('p_reserve','p_trend'))
    fake=r|{'records':[r['records'][0]|{'death':20}]}
    assert not extract(fake)
    print('LIFE231 fixtures passed')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('test','run'))
    p.add_argument('out',nargs='?',default='life231-output')
    a=p.parse_args()
    test() if a.mode=='test' else run(Path(a.out))
