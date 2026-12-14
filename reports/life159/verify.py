"""Recompute all LIFE159 gates from the original observations."""
from pathlib import Path
import hashlib, itertools, json, math, statistics
p=Path(__file__).parent
rows=json.loads((p/'worlds.json').read_text())
ref=json.loads((p/'summary.json').read_text())
N=3072; h=1/64
des=set(itertools.product(range(175000,175064),[0,h],[30,45]))
assert len(rows)==len(des)==256 and {(r['seed'],r['h'],r['cost']) for r in rows}==des
modes=('oneRemote','memoryRandom','memoryActive','awareRandom','awareActive','full')
def sha(b):return hashlib.sha256(b).hexdigest()
def stream(s,n):return b''.join(hashlib.sha256(f'{s}/{i}'.encode()).digest() for i in range(n))
tapes={}
for r in rows:
    seed=r['seed']; x=stream(f'life159-expiry/{seed}',288)
    expiry=bytes(sum((x[i+z]&63==0)<<z for z in range(3)) for i in range(0,3*N,3))
    assert r['expiryHash']==sha(expiry if r['h'] else bytes(N))
    x=stream(f'life157-remote/{seed}',12)
    assert r['coinHash']==sha(bytes((b>>i)&1 for b in x for i in range(8)))
    rh=r['refillHash']; assert len(rh)==64 and int(rh,16)>=0 and tapes.setdefault(seed,rh)==rh
    o=r['oracle']; assert o['live']==(o['life']==N)
    assert set(r['arms'])==set(modes)
    for k,a in r['arms'].items():
        assert a['live']==(a['life']==N) and a['steps']==a['life']+1-a['live']
        assert 0<=a['life']<=o['life']<=N
        assert (0<a['energy']<=o['energy']<=5000) if a['live'] else a['energy']<=0
        assert 0<=a['food']<=a['steps'] and 0<=a['moves']<=a['steps']
        assert 3+a['offers']==a['food']+a['waste']+a['expired']+a['residual']
        assert a['net']==110*a['food']-40*a['steps']-r['cost']*a['moves']
        assert a['energy']==2700+a['net']-a['overflow']
        assert a['readings']==a['steps']*(3 if k=='full' else 2)
        assert 0<=a['queriedOldPositiveEmpty']<=a['queriedOldPositive']<=a['steps']
        if not r['h']:assert a['expired']==a['queriedOldPositiveEmpty']==0
def ci(seq):
    m=statistics.mean(seq)
    w=1.998340542520741*statistics.stdev(seq)/8
    return dict(mean=m,lo=m-w,hi=m+w)
def eq(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for k in x:eq(x[k],y[k])
    else: assert math.isclose(x,y,rel_tol=0,abs_tol=1e-12)
def result(cell):
    return dict(survivors=sum(a['live'] for a in cell),meanLife=statistics.mean(a['life'] for a in cell),
        meanNet=statistics.mean(a['net']/(100*N) for a in cell),
        **{f:sum(a[f] for a in cell) for f in ('expired','queriedOldPositive','queriedOldPositiveEmpty')})
names={'frozenVsNoMemory':('memoryActive','oneRemote'),'frozenVsRandom':('memoryActive','memoryRandom'),
       'awareVsFrozen':('awareActive','memoryActive'),'awareVsRandom':('awareActive','awareRandom'),
       'awareVsNoMemory':('awareActive','oneRemote')}
cells={}
for h0,cost in itertools.product((0,h),(30,45)):
    rr=[r for r in rows if (r['h'],r['cost'])==(h0,cost)]
    cells[f'{h0}/{cost}']=dict(oracle=sum(r['oracle']['live'] for r in rr),
      arms={k:result([r['arms'][k] for r in rr]) for k in modes},
      contrasts={n:{k:ci([(r['arms'][a][f]-r['arms'][b][f])/d for r in rr]) for k,f,d in
          (('lifetime','life',N),('survival','live',1),('net','net',100*N))}
          for n,(a,b) in names.items()})
eq(cells,ref['cells'])
s=cells[f'{h}/45']; a=s['arms']; c=s['contrasts']
lo=lambda n:c[n]['lifetime']['lo']
g=dict(feasible=s['oracle']>=32,visible=a['full']['survivors']>=32,awareViable=a['awareActive']['survivors']>=32,
   awareBetterThanFrozen=lo('awareVsFrozen')>0,awarenessStillBenefitsFromActive=lo('awareVsRandom')>0,
   awarenessBeatsNoMemory=lo('awareVsNoMemory')>0,netNotWorseThanFrozen=c['awareVsFrozen']['net']['lo']>-.05)
frozen=a['memoryActive']['survivors']>=32 and lo('frozenVsNoMemory')>0 and lo('frozenVsRandom')>0
assert g==ref['gates'] and frozen==ref['frozenRetainsBenefit'] and all(g.values())==ref['passed'] and not ref['promotion']
print(json.dumps(dict(worlds=len(rows),ledgers=6*len(rows),coin_streams=64,expiry_streams=64,
    intervals=60,gates=g,frozenRetainsBenefit=frozen,primary=s),indent=2))
