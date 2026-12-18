"""LIFE235: prospective late-horizon transfer of the LIFE234 estimator."""
import argparse,itertools,json,math,statistics as st
from pathlib import Path
from unittest.mock import patch
from neuroevolution import bai_life234_amplitude as prior

SPLITS={'fit':(range(275000,275016),(52301,52433)),
        'holdout':(range(275100,275116),(52501,52609))}
ANCHORS=(35,110,190)
END=220
T95=2.200985 # conservative for 12-16 seed means

def trial(s,w,d):
    apertures=frozenset(t+v for t in ANCHORS for v in (-10,0,20))
    with patch.multiple(prior,ANCHORS=ANCHORS,RECORD_TIMES=apertures,END=END):
        return prior.trial(s,w,d)

def summary(p,cut,fit,size):
    late=[v for v in p if v['t'] in ANCHORS[1:]]
    seeds=sorted({v['seed'] for v in late})
    def effect(k):
        if len(seeds)<12:return None
        values=[st.mean(v[k] for v in late if v['seed']==s) for s in seeds]
        m=st.mean(values);h=T95*st.stdev(values)/math.sqrt(len(values))
        return dict(mean=m,low=m-h,high=m+h)
    normal=effect('brier_gain');shuffled=effect('over_shuffled')
    times={}
    for t in ANCHORS:
        x=[v for v in p if v['t']==t]
        times[str(t)]=dict(eligible=len(x),maximum=128,supported=sum(v['supported'] for v in x),
            event=sum(v['y'] for v in x),high=sum(v['high'] for v in x))
    support=sum(v['supported'] for v in late)
    ok=bool(normal and shuffled and len(late)>=128 and support>=.25*len(late)
        and normal['mean']>=.01 and normal['low']>0 and shuffled['low']>0)
    return dict(episodes=size,fit_windows=len(fit),holdout_windows=len(p),fit_median=cut,anchor=times,
        late_windows=len(late),late_seeds=len(seeds),late_supported=support,vs_baseline=normal,
        vs_shuffled=shuffled,signal=ok,promotion=False)

def run(out):
    data={a:[] for a in SPLITS}; ledger=[]
    for part,(ss,ww) in SPLITS.items():
        for s,w,d in itertools.product(ss,ww,prior.DOSES):
            r,win=trial(s,w,d)
            ledger.append({k:r[k] for k in ('seed','world','dose','seconds','records','meals','contacts')}|{'split':part})
            data[part].extend(win)
    assert len(ledger)==128
    cut,p=prior.estimate(data['fit'],data['holdout'])
    result=summary(p,cut,data['fit'],len(ledger))
    out.mkdir(parents=True,exist_ok=True)
    for k,v in [('summary',result),('predictions',p),('fit',data['fit']),('worlds',ledger)]:
        (out/(k+'.json')).write_text(json.dumps(v,allow_nan=False))
    print(json.dumps(result))

def test():
    args=(275990,52301,5)
    r,win=trial(*args)
    assert r==prior.base.trial(*args,'native',END)
    assert win and {v['t'] for v in win}.issubset(ANCHORS)
    cut,p=prior.estimate(win,win)
    assert len(p)==len(win) and not summary(p,cut,win,1)['signal']
    print('LIFE235 fixtures passed')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('test','run'))
    p.add_argument('out',nargs='?',default='life235-output')
    a=p.parse_args()
    test() if a.mode=='test' else run(Path(a.out))
