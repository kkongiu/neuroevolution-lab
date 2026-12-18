"""LIFE246 read-only integration of local contact history with reserve-risk forecasting."""
import argparse, itertools, json, math, statistics as st
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch
from neuroevolution import bai_life244_contact_transfer as frozen
from neuroevolution import bai_life242_contact_forecast as prior

SEEDS=range(286100,286112)
WORLDS=(54217,54229,54251)
DOSES=(3,9)
ARMS=frozen.ARMS

def trial(seed,world,dose,arm):
    seen={}; base=prior.contacts.base.BASE_AGENT
    original=base.decide; dt=prior.contacts.sim.DT
    def observe(a,food,snapshot,t,mode):
        # The flag at a decision is for the preceding completed movement.
        i=a.individual.individual_id; k=round(t/dt)-1
        val=bool(a.w.body.prev_collision)
        assert seen.setdefault((i,k),val)==val
        return original(a,food,snapshot,t,mode)
    with patch.object(base,'decide',observe):
        r,raw=prior.contacts.observe((seed,world,dose,arm),seconds=120)
    assert r==prior.contacts.base.trial(seed,world,dose,arm,seconds=120)
    actual=defaultdict(set)
    for k,i,_,_,wall,peer,*rest in raw:
        if wall or peer:actual[i].add(k)
    windows=prior.reserve.extract(r)
    for w in windows:
        i=w['founder'];end=round(w['t']/dt);start=end-round(10/dt)
        ks=range(start+3,end,4); av=[k for k in ks if (i,k) in seen]
        w['available']=len(av); w['window_ticks']=len(ks)
        w['true_contacts']=sum(k in actual[i] for k in range(start,end))
        w['local_contacts']=sum(seen[i,k] for k in av)
    return r,windows

def predict(w,cells,pop):
    real=frozen.score(w|{'contacts10':w['true_contacts']},cells,pop)
    local=frozen.score(w|{'contacts10':w['local_contacts']},cells,pop)
    base=real['baseline']; ok=w['available']==w['window_ticks']
    return w|dict(baseline=base,observer=real['contact'],local=local['contact'] if ok else base,
                  sham=local['sham'] if ok else base,supported=ok and local['supported'])

def summarize(h):
    effects={}
    for m in ['baseline','observer','sham']:
        g=defaultdict(list)
        for r in h:g[r['seed']].append((r[m]-r['y'])**2-(r['local']-r['y'])**2)
        assert set(g)==set(SEEDS)
        a=[st.mean(g[s]) for s in SEEDS];m0=st.mean(a);d=2.200985*st.stdev(a)/math.sqrt(len(a))
        effects[m]=dict(mean=m0,low=m0-d,high=m0+d,by_seed=a)
    full=sum(r['available']==r['window_ticks'] for r in h)
    t=sum(r['true_contacts']>0 for r in h)
    p=sum(r['local_contacts']>0 and r['available']==r['window_ticks'] for r in h)
    both=sum(r['true_contacts']>0 and r['local_contacts']>0 and r['available']==r['window_ticks'] for r in h)
    f1=2*both/(t+p) if t+p else 0
    s=sum(r['supported'] for r in h);a=effects['baseline'];o=effects['observer']
    gate=len(h)>=432 and full>=.95*len(h) and s>=.25*len(h) and f1>=.9 and a['mean']>=.01 and min(a['low'],effects['sham']['low'])>0 and o['low']>=-.005
    return dict(episodes=144,windows=len(h),full=full,supported=s,events=sum(r['y'] for r in h),
        observer_positive=t,local_positive=p,both_positive=both,f1=f1,effects=effects,gate=gate,promotion=False)

def test(cells,pop):
    for a in ARMS:
        _,ws=trial(286999,WORLDS[0],DOSES[0],a)
        assert ws and all(w['available']==50 for w in ws)
        for w in ws:
            r=predict(w,cells,pop)
            assert all(0<=r[k]<=1 for k in ['baseline','observer','local','sham'])
            q=predict(w|{'available':0},cells,pop)
            assert q['local']==q['sham']==q['baseline'] and not q['supported']
    print('LIFE246 observer identity and bounded history fixtures passed')

def run(cells,pop,out):
    ledger=[];pred=[]
    for seed,world,dose in itertools.product(SEEDS,WORLDS,DOSES):
        matched=[]
        for a in ARMS:
            r,x=trial(seed,world,dose,a)
            matched.append((r['founders'],r['pulses']))
            ledger.append({k:r[k] for k in ('seed','world','dose','arm','seconds','pulses','founders','records','meals','contacts','alive')})
            pred.extend(predict(w,cells,pop) for w in x)
        assert matched[0]==matched[1]
    assert len(ledger)==144
    s=summarize(pred);out.mkdir(exist_ok=True,parents=True)
    for name,obj in [('worlds',ledger),('predictions',pred),('summary',s)]:
        (out/(name+'.json')).write_text(json.dumps(obj,allow_nan=False,separators=(',',':'))+'\n')
    print(json.dumps(s))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('test','run'))
    p.add_argument('frozen',type=Path);p.add_argument('sha')
    p.add_argument('--out',type=Path,default=Path('life246-output'))
    args=p.parse_args()
    cells,pop=frozen.load(args.frozen,args.sha)
    if args.mode=='test': test(cells,pop)
    else: run(cells,pop,args.out)
