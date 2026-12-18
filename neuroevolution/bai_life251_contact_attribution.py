"""LIFE251: passive attribution of peer versus wall contacts."""
import argparse,itertools,json,math,random,statistics as st
from collections import defaultdict
from pathlib import Path
from neuroevolution import bai_life245_debit_control as prior

SPLITS={'fit':(range(291000,291016),(54701,54713)),
        'holdout':(range(291100,291112),(54727,54739))}
DOSES=(3,9)
ARMS=('native','local')
DT=prior.DT
N=round(10/DT)

def trial(seed,world,dose,arm):
    r,events=prior.prior.contacts.observe((seed,world,dose,arm),seconds=120)
    by=defaultdict(list)
    for k,i,c,_,wall,peer,*_ in events:by[i].append((k,c,wall,peer))
    rows=prior.prior.reserve.extract(r)
    for x in rows:
        stop=round(x['t']/DT)
        v=[(c,w,p) for k,c,w,p in by[x['founder']] if stop-N<=k<stop]
        assert len(v)==N
        x.update(debit10=sum(c for c,_,_ in v),peer10=sum(p for _,_,p in v),wall10=sum(w for _,w,_ in v),
                 union10=sum(w or p for _,w,p in v),both10=sum(w and p for _,w,p in v))
        assert x['union10']==x['peer10']+x['wall10']-x['both10']
    return r,rows

def features(r,extra=None):
    f=prior.features(r)+[r['union10']/N]
    return f if extra is None else f+[extra/N]

def fitted(rows):
    groups=defaultdict(list);real=[r['peer10'] for r in rows]; perm=real.copy()
    for i,r in enumerate(rows):
        groups[r['arm'],r['t'],r['dose'],int(r['debit10']//2),min(3,r['union10']*4//N)].append(i)
    rng=random.Random(251009)
    for _,ls in sorted(groups.items()):
        z=[real[i] for i in ls];rng.shuffle(z)
        assert sorted(z)==sorted(real[i] for i in ls)
        for i,v in zip(ls,z,strict=True):perm[i]=v
    y=[r['y'] for r in rows];assert set(y)=={0,1}
    w={k:prior.fit([features(r,a) for r,a in zip(rows,col,strict=True)],y) for k,col in
       [('base',[None]*len(rows)),('peer',real),('sham',perm),('wall',[r['wall10'] for r in rows])]}
    return w,perm

def predict(r,w):
    return r|{k:prior.logistic(sum(a*b for a,b in zip(vec,features(r,None if k=='base' else r['wall10'] if k=='wall' else r['peer10']),strict=True))) for k,vec in w.items()}

def summarize(rows,fit,perm,n):
    effects={}
    for k in ('base','sham','wall'):
        by=defaultdict(list)
        for r in rows:by[r['seed']].append((r[k]-r['y'])**2-(r['peer']-r['y'])**2)
        assert set(by)==set(SPLITS['holdout'][0])
        v=[st.mean(g) for _,g in sorted(by.items())];m=st.mean(v);h=2.200985*st.stdev(v)/math.sqrt(len(v))
        effects[k]=dict(mean=m,low=m-h,high=m+h,by_seed=v)
    y=sum(r['y'] for r in rows);peer=sum(r['peer10']>0 for r in rows);wall=sum(r['union10']>0 and r['peer10']==0 for r in rows)
    gate=len(rows)>=432 and min(y,len(rows)-y)>=50 and min(peer,wall)>=40 and effects['base']['mean']>=.003 and effects['sham']['mean']>=.003 and min(effects[k]['low'] for k in ('base','sham'))>0
    return dict(episodes=n,fit_windows=len(fit),holdout_windows=len(rows),events=y,peer_windows=peer,wall_only_windows=wall,
                overlap_ticks=sum(r['both10'] for r in rows),shuffled=sum(r['peer10']!=v for r,v in zip(fit,perm,strict=True)),effects=effects,gate=gate,promotion=False)

def test():
    r,u=trial(291999,54701,9,'local')
    assert r['records'] and u and all(N>=x['union10']>=x['peer10'] for x in u)
    a=u[0]|dict(union10=N,peer10=0,wall10=N,both10=0,y=0)
    b=a|dict(peer10=N,wall10=0,y=1)
    w,p=fitted([a,b]*10)
    x,z=predict(a,w),predict(b,w)
    assert x['base']==z['base'] and x['peer']<z['peer'] and x['wall']<z['wall']
    assert 0<sum(i!=r['peer10'] for i,r in zip(p,[a,b]*10,strict=True))<len(p)
    print('LIFE251 fixtures passed')

def run(out):
    data={s:[] for s in SPLITS};worlds=[]
    assert not set(SPLITS['fit'][0])&set(SPLITS['holdout'][0])
    assert not set(SPLITS['fit'][1])&set(SPLITS['holdout'][1])
    for split,(ss,ww) in SPLITS.items():
        for s,w,d in itertools.product(ss,ww,DOSES):
            match=[]
            for a in ARMS:
                r,u=trial(s,w,d,a);match.append((r['founders'],r['pulses']));data[split]+=u
                worlds.append({'split':split,**{k:r[k] for k in ('seed','world','dose','arm','seconds','pulses','founders','records','meals','contacts','alive')}})
            assert match[0]==match[1]
    assert len(worlds)==224
    f=data['fit'];w,p=fitted(f);q=[predict(v,w) for v in data['holdout']]
    out.mkdir(exist_ok=True,parents=True)
    for n,o in [('worlds',worlds),('fit',f),('sham_column',p),('weights',w),('predictions',q),('summary',summarize(q,f,p,len(worlds)))]:
        (out/(n+'.json')).write_text(json.dumps(o,separators=(',',':'),allow_nan=False)+'\n')
    print((out/'summary.json').read_text())

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('test','run'));p.add_argument('--out',type=Path,default=Path('life251-output'))
    a=p.parse_args()
    test() if a.mode=='test' else run(a.out)
