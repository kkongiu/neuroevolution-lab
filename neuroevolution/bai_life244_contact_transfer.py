"""LIFE244: frozen transport of LIFE242 calibration to shifted toy worlds."""
import argparse, hashlib, itertools, json, statistics as stats
from pathlib import Path
from neuroevolution import bai_life242_contact_forecast as frozen

SEEDS=range(284100,284112)
WORLDS=(54011,54037,54059)
DOSES=(3,9)
ARMS=frozen.ARMS

def load(file,expected):
    raw=file.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==expected
    d=json.loads(raw)
    cells={tuple(x[:4]):x[4:] for x in d['cells']}
    assert len(cells)==len(d['cells'])
    assert sum(sum(x[0]) for x in cells.values())==d['fit_windows']==576
    assert sum(sum(x[1]) for x in cells.values())==d['fit_events']
    for n,z,v in cells.values():
        assert sum(z)==sum(v) and all(0<=a<=b and 0<=c<=b for a,b,c in zip(z,n,v,strict=True))
    return cells,(d['fit_events']+1)/(d['fit_windows']+2)

def score(r,cells,pop):
    k=(r['arm'],r['t'],int(r['reserve']//20),(r['trend']>3)-(r['trend']<-3))
    n,z,v=cells.get(k,((0,0),(0,0),(0,0)))
    b=int(r['contacts10']>0)
    p0=(8*pop+sum(z))/(8+sum(n))
    supported=min(n)>=3
    return r|dict(baseline=p0,contact=(8*p0+z[b])/(8+n[b]) if supported else p0,
                  sham=(8*p0+v[b])/(8+n[b]) if supported else p0,supported=supported)

def test(cells,pop,old=None):
    if old:
        rows=json.loads(old.read_text())
        assert len(rows)==576
        for r in rows:
            assert score(r,cells,pop)==r
    for a in ARMS:
        r,x=frozen.trial(284999,WORLDS[0],DOSES[0],a)
        assert r['dose']==DOSES[0] and x
        assert all(0<=score(w,cells,pop)['contact']<=1 for w in x)
    print('LIFE244 frozen calibration / shifted fixtures passed')

def run(cells,pop,out):
    ledger=[]; pred=[]
    for seed,world,dose in itertools.product(SEEDS,WORLDS,DOSES):
        matched=[]
        for a in ARMS:
            r,x=frozen.trial(seed,world,dose,a)
            matched.append((r['pulses'],r['founders']))
            ledger.append({k:r[k] for k in ('seed','world','dose','arm','seconds','pulses',
                'founders','records','meals','contacts','alive')})
            pred.extend(score(w,cells,pop) for w in x)
        assert matched[0]==matched[1]
    assert len(ledger)==144 and {r['seed'] for r in pred}==set(SEEDS)
    summary=frozen.summarize([],pred,len(ledger))
    groups={}
    for d,a in itertools.product(DOSES,ARMS):
        x=[r for r in pred if r['dose']==d and r['arm']==a]
        assert x
        groups[f'{d}/{a}']={'n':len(x),'support':sum(r['supported'] for r in x),
            'baseline_gain':stats.mean((r['baseline']-r['y'])**2-(r['contact']-r['y'])**2 for r in x)}
    summary['groups']=groups
    summary['fit_windows']=576
    summary['gate']=summary['gate'] and all(g['baseline_gain']>=0 for g in groups.values())
    out.mkdir(exist_ok=True,parents=True)
    for name,obj in [('worlds',ledger),('predictions',pred),('summary',summary)]:
        (out/(name+'.json')).write_text(json.dumps(obj,allow_nan=False,separators=(',',':'))+'\n')
    print(json.dumps(summary))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('test','run'))
    p.add_argument('frozen',type=Path)
    p.add_argument('sha')
    p.add_argument('--old',type=Path)
    p.add_argument('--out',type=Path,default=Path('life244-output'))
    args=p.parse_args()
    cells,pop=load(args.frozen,args.sha)
    if args.mode=='test': test(cells,pop,args.old)
    else: run(cells,pop,args.out)
