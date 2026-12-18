"""LIFE245: contact prediction against a baseline with recent gross debit."""
import argparse, itertools, json, math, random, statistics as stats
from collections import defaultdict
from pathlib import Path
from neuroevolution import bai_life242_contact_forecast as prior

SPLITS={'fit':(range(285000,285016),(54101,54127)),
        'holdout':(range(285100,285112),(54133,54163))}
DOSES=(3,9)
ARMS=prior.ARMS
DT=prior.contacts.sim.DT

def trial(seed,world,dose,arm):
    r,events=prior.contacts.observe((seed,world,dose,arm),seconds=120)
    by=defaultdict(list)
    for k,i,c,_,wall,peer,*rest in events:
        by[i].append((k,c,bool(wall or peer)))
    rows=prior.reserve.extract(r)
    for x in rows:
        stop=round(x['t']/DT);n=round(10/DT)
        v=[(c,b) for k,c,b in by[x['founder']] if stop-n<=k<stop]
        assert len(v)==n
        x['debit10']=sum(c for c,_ in v)
        x['contacts10']=sum(b for _,b in v)
        assert math.isfinite(x['debit10']) and x['debit10']>=0
    return r,rows

def features(r,b=None):
    clip=lambda x:max(-4.,min(4.,x))
    x=[1.,float(r['arm']=='local'),(r['t']-50)/30,clip((r['reserve']-50)/25),
       clip(r['trend']/10),clip((r['debit10']-8)/4)]
    if b is not None:x.append(float(b))
    return x

def logistic(x):
    return 1/(1+math.exp(-max(-40.,min(40.,x))))

def fit(xs,ys):
    w=[0.]*len(xs[0]); n=len(xs)
    for _ in range(500):
        g=[0.]*len(w)
        for x,y in zip(xs,ys,strict=True):
            z=logistic(sum(a*b for a,b in zip(w,x,strict=True)))-y
            for j,v in enumerate(x):g[j]+=z*v
        for j in range(len(w)):
            w[j]-=.15*(g[j]/n+(.02*w[j] if j else 0))
    return w

def fitted(rows):
    assert rows and {r['y'] for r in rows}=={0,1}
    ix=defaultdict(list);bits=[r['contacts10']>0 for r in rows]
    for i,r in enumerate(rows):
        ix[r['arm'],r['t'],r['dose'],int(r['debit10']//2)].append(i)
    rng=random.Random(245009); sham=bits.copy()
    for _,ls in sorted(ix.items()):
        z=[bits[i] for i in ls];rng.shuffle(z)
        for i,b in zip(ls,z,strict=True):sham[i]=b
    return {k:fit([features(r,b) for r,b in zip(rows,col,strict=True)],[r['y'] for r in rows])
            for k,col in [('baseline',[None]*len(rows)),('contact',bits),('sham',sham)]}

def predict(r,weights):
    return r|{k:logistic(sum(a*b for a,b in zip(w,features(r,None if k=='baseline' else r['contacts10']>0),strict=True)))
              for k,w in weights.items()}

def summary(rows,n,fit_n):
    effects={}
    for m in ['baseline','sham']:
        group=defaultdict(list)
        for r in rows:group[r['seed']].append((r[m]-r['y'])**2-(r['contact']-r['y'])**2)
        assert set(group)==set(SPLITS['holdout'][0])
        vals=[stats.mean(v) for _,v in sorted(group.items())]
        mu=stats.mean(vals); ci=2.200985*stats.stdev(vals)/math.sqrt(len(vals))
        effects[m]={'mean':mu,'low':mu-ci,'high':mu+ci,'by_seed':vals}
    events=sum(r['y'] for r in rows)
    gate=len(rows)>=432 and min(events,len(rows)-events)>=50 and effects['baseline']['mean']>=.01 and min(v['low'] for v in effects.values())>0
    return dict(episodes=n,fit_windows=fit_n,holdout_windows=len(rows),events=events,effects=effects,gate=gate,promotion=False)

def run(out):
    ledgers=[];data={s:[] for s in SPLITS}
    for split,(ss,ww) in SPLITS.items():
        for seed,world,dose in itertools.product(ss,ww,DOSES):
            match=[]
            for arm in ARMS:
                r,rows=trial(seed,world,dose,arm)
                data[split]+=rows
                match.append((r['pulses'],r['founders']))
                ledgers.append({'split':split,**{k:r[k] for k in ('seed','world','dose','arm','seconds','pulses','founders','records','meals','contacts','alive')}})
            assert match[0]==match[1]
    assert len(ledgers)==224
    w=fitted(data['fit']); h=[predict(r,w) for r in data['holdout']]
    s=summary(h,len(ledgers),len(data['fit']))
    out.mkdir(exist_ok=True,parents=True)
    for name,obj in [('worlds',ledgers),('fit',data['fit']),('weights',w),('predictions',h),('summary',s)]:
        (out/(name+'.json')).write_text(json.dumps(obj,allow_nan=False,separators=(',',':'))+'\n')
    print(json.dumps(s))

def test():
    r,x=trial(285999,54101,3,'native')
    assert x and all(a['debit10']<=next(f['cost'] for f in r['records'] if f['id']==a['founder']) for a in x)
    a=x[0]|{'contacts10':0,'y':0}
    b=a|{'contacts10':1,'y':1}
    w=fitted([a,b]*10)
    p,q=predict(a,w),predict(b,w)
    assert p['baseline']==q['baseline'] and p['contact']<p['baseline']<q['contact']
    print('LIFE245 observer and nested prediction fixtures passed')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('test','run'))
    p.add_argument('out',type=Path,nargs='?',default=Path('life245-output'))
    a=p.parse_args()
    test() if a.mode=='test' else run(a.out)
