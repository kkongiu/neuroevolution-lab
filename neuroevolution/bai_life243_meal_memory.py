"""LIFE243: does recent meal memory predict another meal beyond current state?"""
import argparse,itertools,json,math,random,statistics as st
from collections import defaultdict
from pathlib import Path
from neuroevolution import bai_life223_contact_audit as contacts
from neuroevolution import bai_life231_reserve_prediction as reserve

SPLITS={'fit':(range(283000,283016),(53917,53923)),
        'holdout':(range(283100,283116),(53939,53951))}
DOSES=(5,12)
ARMS=('native','local')

def trial(seed,world,dose,arm):
    r,events=contacts.observe((seed,world,dose,arm),seconds=120)
    cc,mm=defaultdict(set),defaultdict(set)
    for k,id,_,_,wall,peer,*rest in events:
        if wall or peer: cc[id].add(k)
        if rest[-1]: mm[id].add(k)
    windows=reserve.extract(r)
    for w in windows:
        t=w['t'];id=w['founder'];k=round(t/contacts.sim.DT)
        span=round(10/contacts.sim.DT)
        w['contacts10']=sum(k-span<=i<k for i in cc[id])
        w['meal20']=sum(k-2*span<=i<k for i in mm[id])
        w['future_meals20']=sum(k<=i<k+2*span for i in mm[id])
        w['y']=int(w['future_meals20']>0)
    return r,windows

def estimate(fit,holdout):
    cells=defaultdict(list)
    def key(r):
        trend= -1 if r['trend'] < -3 else 1 if r['trend'] > 3 else 0
        return r['arm'],r['t'],int(r['reserve']//30),trend,r['contacts10']>0
    def flag(r):return r['meal20']>0
    for r in fit:cells[key(r)].append((flag(r),r['y']))
    rng=random.Random(243009);sham={}
    for k,data in sorted(cells.items()):
        flags=[f for f,_ in data];rng.shuffle(flags)
        sham[k]=list(zip(flags,(z for _,z in data),strict=True))
    pop=(1+sum(r['y'] for r in fit))/(len(fit)+2)
    result=[]
    for r in holdout:
        k=key(r);a=cells.get(k,[]);f=flag(r)
        p0=(8*pop+sum(z for _,z in a))/(8+len(a))
        support=min(sum(b for b,_ in a),sum(not b for b,_ in a))>=3
        def pred(xx):
            v=[z for b,z in xx if b==f]
            return (8*p0+sum(v))/(8+len(v)) if support else p0
        result.append(r|dict(baseline=p0,recent=pred(a),sham=pred(sham.get(k,[])),supported=support))
    return result

def summarize(fit,hh,n):
    seeds=sorted({r['seed'] for r in hh});effects={}
    for model in ('baseline','sham'):
        grouped=defaultdict(list)
        for r in hh:grouped[r['seed']].append((r[model]-r['y'])**2-(r['recent']-r['y'])**2)
        vals=[st.mean(grouped[s]) for s in seeds]
        if len(vals)<2:effects[model]=None;continue
        m=st.mean(vals);q=2.131450*st.stdev(vals)/math.sqrt(len(vals))
        effects[model]=dict(mean=m,low=m-q,high=m+q,by_seed=vals)
    s=sum(r['supported'] for r in hh);a,b=effects['baseline'],effects['sham']
    gate=bool(len(seeds)==16 and len(hh)>=384 and s>=.25*len(hh)
        and a and b and a['mean']>=.01 and min(a['low'],b['low'])>0)
    return dict(episodes=n,fit_windows=len(fit),holdout_windows=len(hh),supported_holdout=s,
        events=sum(r['y'] for r in hh),recent_holdout=sum(r['meal20']>0 for r in hh),
        effects=effects,gate=gate,promotion=False)

def run(out):
    data={s:[] for s in SPLITS};worlds=[]
    assert not set(SPLITS['fit'][0])&set(SPLITS['holdout'][0])
    assert not set(SPLITS['fit'][1])&set(SPLITS['holdout'][1])
    for split,(ss,ww) in SPLITS.items():
        for seed,world,dose in itertools.product(ss,ww,DOSES):
            both=[]
            for arm in ARMS:
                r,u=trial(seed,world,dose,arm)
                both.append((r['founders'],r['pulses']))
                worlds.append({k:r[k] for k in ('seed','world','dose','arm','seconds','founders','pulses','records','meals','contacts','alive')}|{'split':split})
                data[split].extend(u)
            assert both[0]==both[1]
    assert len(worlds)==256
    p=estimate(data['fit'],data['holdout']);s=summarize(data['fit'],p,len(worlds))
    out.mkdir(exist_ok=True,parents=True)
    for name,obj in [('worlds',worlds),('fit',data['fit']),('predictions',p),('summary',s)]:
        (out/(name+'.json')).write_text(json.dumps(obj,allow_nan=False,separators=(',',':'))+'\n')
    print(json.dumps(s))

def test():
    for arm in ARMS:
        r,x=trial(283999,53917,5,arm)
        assert x and all(w['y'] in (0,1) and w['contacts10']>=0 for w in x)
        same=[a|{'meal20':0} for a in x]
        assert all(not a['supported'] and a['baseline']==a['recent']==a['sham'] for a in estimate(same,same))
    fixed=[dict(arm='native',t=20,reserve=55,trend=-3,contacts10=0,meal20=i%2,y=i%2) for i in range(24)]
    n,y=estimate(fixed,fixed[:2])
    assert n['recent']<n['baseline'] and y['recent']>y['baseline']
    print('LIFE243 fixtures passed')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('test','run'))
    p.add_argument('out',nargs='?',default='life243-output')
    a=p.parse_args()
    test() if a.mode=='test' else run(Path(a.out))
