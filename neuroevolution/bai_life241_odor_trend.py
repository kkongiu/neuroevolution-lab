"""LIFE241: does recent simulated odor change add prospective information?"""
import argparse,itertools,json,math,random,statistics as st
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch
from neuroevolution import bai_life222_feasibility as base

SPLITS={'fit':(range(281000,281016),(53711,53719)),
        'holdout':(range(281100,281116),(53731,53759))}
ANCHORS=(35,65,95)
TIMES={t+i for t in ANCHORS for i in (-8,-4,0,20)}
END=120
DOSES=(5,12)

def trial(seed,world,dose):
    observations={}
    cls=base.BASE_AGENT
    original=cls.decide
    def decide(a,food,snapshot,t,mode):
        original(a,food,snapshot,t,mode)
        k=round(t)
        if k not in TIMES or abs(k-t)>1e-7:return
        odor=max(base.sim.enc.fields.odor(a.w,a.eye)[0]) if k in ANCHORS or k+4 in ANCHORS or k+8 in ANCHORS else None
        assert odor is None or math.isfinite(odor) and 0<=odor<=1
        observations[a.individual.individual_id,k]=(a.w.body.energy,a.meals,odor)
    with patch.object(cls,'decide',decide):
        r=base.trial(seed,world,dose,'native',END)
    windows=[]
    for f in r['records']:
        id=f['id']
        for k in ANCHORS:
            now=observations.get((id,k))
            if now is None:
                assert f['death'] is not None and f['death']<=k+1e-7
                continue
            p,q=(observations[id,k-d] for d in (8,4))
            end=observations.get((id,k+20))
            if end is None:
                assert f['death'] is not None and f['death']<=k+20+1e-7
            outcome=end[1] if end else f['meals']
            assert p[1]<=q[1]<=now[1]<=outcome<=f['meals']
            windows.append(dict(seed=seed,world=world,dose=dose,id=id,t=k,reserve=now[0],
             prior_meals=p[1],meals=now[1],end_meals=outcome,dead_before_end=end is None,
             smell=[p[2],q[2],now[2]]))
    return r,windows

def estimate(fit,holdout):
    cut=st.median(r['smell'][2] for r in fit)
    y=lambda r:int(r['end_meals']>r['meals'])
    key=lambda r:(r['t'],int(r['reserve']//30),r['meals']>r['prior_meals'],r['smell'][2]>cut)
    trend=lambda r:r['smell'][2]>(r['smell'][0]+r['smell'][1])/2
    static=lambda r:r['smell'][2]>cut
    cells=defaultdict(list)
    for r in fit:cells[key(r)].append((trend(r),y(r)))
    rng=random.Random(241009)
    sham={}
    for k,data in sorted(cells.items()):
        flags=[f for f,_ in data]
        rng.shuffle(flags)
        sham[k]=list(zip(flags,(z for _,z in data),strict=True))
    prior=(1+sum(map(y,fit)))/(len(fit)+2)
    result=[]
    for r in holdout:
        k=key(r);flag=trend(r);a=cells.get(k,[])
        p0=(sum(z for _,z in a)+8*prior)/(len(a)+8)
        supported=sum(f==flag for f,z in a)>=3 and sum(f!=flag for f,z in a)>=3
        def pred(cell):
            v=[z for f,z in cell if f==flag]
            return (sum(v)+8*p0)/(len(v)+8) if supported else p0
        result.append(r|dict(high=static(r),rising=flag,supported=supported,
            y=y(r),baseline=p0,trend=pred(a),sham=pred(sham.get(k,[]))))
    return cut,result

def summary(fit,hh,cut,n):
    seeds=sorted({r['seed'] for r in hh})
    effect={}
    for model in ('baseline','sham'):
        grouped=defaultdict(list)
        for r in hh:grouped[r['seed']].append((r[model]-r['y'])**2-(r['trend']-r['y'])**2)
        vals=[st.mean(grouped[s]) for s in seeds]
        if len(vals)<2:effect[model]=None;continue
        m=st.mean(vals);h=2.200985*st.stdev(vals)/math.sqrt(len(vals))
        effect[model]=dict(mean=m,low=m-h,high=m+h,by_seed=vals)
    support=sum(r['supported'] for r in hh)
    a,b=effect['baseline'],effect['sham']
    gate=bool(len(seeds)==16 and len(hh)>=192 and support>=.25*len(hh)
        and a and b and a['mean']>=.01 and a['low']>0 and b['low']>0)
    return dict(episodes=n,fit_windows=len(fit),holdout_windows=len(hh),fit_median=cut,
        supported_holdout=support,events=sum(r['y'] for r in hh),
        rising_holdout=sum(r['rising'] for r in hh),effect=effect,gate=gate,promotion=False)

def run(out):
    data={s:[] for s in SPLITS};worlds=[]
    assert not set(SPLITS['fit'][0])&set(SPLITS['holdout'][0])
    assert not set(SPLITS['fit'][1])&set(SPLITS['holdout'][1])
    for split,(ss,ww) in SPLITS.items():
        for seed,world,dose in itertools.product(ss,ww,DOSES):
            r,u=trial(seed,world,dose)
            worlds.append({k:r[k] for k in ('seed','world','dose','seconds','founders','pulses','records','meals','contacts','alive')}|{'split':split})
            data[split].extend(u)
    assert len(worlds)==128
    cut,p=estimate(data['fit'],data['holdout'])
    result=summary(data['fit'],p,cut,len(worlds))
    out.mkdir(exist_ok=True,parents=True)
    for name,obj in [('worlds',worlds),('fit',data['fit']),('predictions',p),('summary',result)]:
        (out/(name+'.json')).write_text(json.dumps(obj,allow_nan=False,separators=(',',':'))+'\n')
    print(json.dumps(result))

def test():
    args=(281999,53711,5)
    r,u=trial(*args)
    assert r==base.trial(*args,'native',END) and u
    assert {x['t'] for x in u}<=set(ANCHORS)
    same=[x|{'smell':[.5,.5,.5]} for x in u]
    assert all(not x['supported'] and x['baseline']==x['trend']==x['sham'] for x in estimate(same,same)[1])
    sample=[dict(t=35,reserve=50,meals=0,prior_meals=0,end_meals=i%2,smell=[.4 if i%2 else .6,.5,.5]) for i in range(24)]
    cut,p=estimate(sample,sample[:2])
    assert cut==.5 and p[0]['trend']<p[0]['baseline']<p[1]['trend']
    print('LIFE241 fixtures passed')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('test','run'))
    p.add_argument('out',nargs='?',default='life241-output')
    a=p.parse_args()
    test() if a.mode=='test' else run(Path(a.out))
