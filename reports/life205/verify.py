import json, statistics as st, zipfile
from pathlib import Path
with zipfile.ZipFile(Path(__file__).with_name('source.zip')) as z:
    rows=json.loads(z.read('world-ledgers.json')); out=json.loads(z.read('summary.json'))
L=['shelf','fork']; C=['novelStable','doubleShift','dropout']; M=C+['null']; S=range(245000,245064)
A=['compact','direct','directFixed','oldest']
ix={(r['seed'],r['layout'],r['mode'],r['arm']):r for r in rows}
assert len(rows)==len(ix)==2048 and all((s,l,m,a) in ix for s in S for l in L for m in M for a in A)
common=all(r['warm']['energy']>0 and r['warm']==ix[s,l,m,'direct']['warm'] for (s,l,m,a),r in ix.items())
physical=all(abs(44+12*r['food']-r['spend']-r['loss']-r['energy'])<1e-7 and 0<=r['maxStep']<=1+1e-8 for r in rows)
viable=all(sum(ix[s,l,m,a]['alive'] for s in S)>=56 for l in L for m in M for a in A)
def check(d,stored):
    mu=st.mean(d); h=1.998341*st.stdev(d)/8
    assert all(abs(stored[t]-v)<1e-10 for t,v in zip(('mean','lo','hi'),(mu,mu-h,mu+h)))
for a in A[1:]:
    e=out['effects'][a]
    for k,ms,field in [('net',C,'net'),('nullNet',['null'],'net'),('early',C[1:],'early'),*[(k,C,k) for k in ('alive','low','steps','empty','nodes','forecastWeightVisits')]]:
        check([st.mean(ix[s,l,m,'compact'][field]-ix[s,l,m,a][field] for l in L for m in ms) for s in S],e[k])
check([st.mean(ix[s,l,m,'compact']['forecastWeightVisits']/ix[s,l,m,'direct']['forecastWeightVisits'] for l in L for m in C) for s in S],out['workRetained'])
d=out['effects']['direct']
assert out['gates']==dict(ledger=physical,matchedScout=common,viability=viable,
    halfWeights=all(r['activeWeights']==(12 if r['arm']=='compact' else 24) for r in rows),
    reducedForecastWork=out['workRetained']['hi']<.75,netNI=d['net']['lo']>-.005,earlyNI=d['early']['lo']>-.02,nullNI=d['nullNet']['lo']>-.005,
    safety=d['alive']['lo']>-.05 and d['low']['hi']<5,exceedsFixed=out['effects']['directFixed']['net']['lo']>0)
assert out['qualifiesWithinBridge']==all(out['gates'].values()) and not out['promotion'] and not out['originalEcologyTested']
print('2048 ledgers,',sum(r['alive'] for r in rows),'survived; 28 paired intervals and 10 gates recomputed')
