import json, statistics as st, zipfile
from pathlib import Path
with zipfile.ZipFile(Path(__file__).with_name('source.zip')) as z:
    rows=json.loads(z.read('world-ledgers.json'))
    out=json.loads(z.read('summary.json'))
L=['shelf','fork']; C=['novelStable','doubleShift','dropout']; M=C+['null']; S=range(244000,244064)
A=['cueGate','shamGate','direct','integrated','withoutCue']
ix={(r['seed'],r['layout'],r['mode'],r['arm']):r for r in rows}
assert len(rows)==len(ix)==2560 and all((s,l,m,a) in ix for s in S for l in L for m in M for a in A)
common=all(r['warm']['energy']>0 and r['warm']==ix[s,l,m,'direct']['warm'] for (s,l,m,a),r in ix.items())
physical=all(abs(44+12*r['food']-r['spend']-r['loss']-r['energy'])<1e-7 and 0<=r['maxStep']<=1+1e-8 for r in rows)
viable=all(sum(ix[s,l,m,a]['alive'] for s in S)>=56 for l in L for m in M for a in A)
def value(r,k): return r['planned']/r['decisions'] if k=='fraction' and r['decisions'] else (0 if k=='fraction' else r[k])
def check(a,ms,k,stored):
    d=[st.mean(value(ix[s,l,m,'cueGate'],k)-value(ix[s,l,m,a],k) for l in L for m in ms) for s in S]
    mu=st.mean(d); h=1.998341*st.stdev(d)/8
    assert all(abs(stored[t]-v)<1e-11 for t,v in zip(('mean','lo','hi'),(mu,mu-h,mu+h)))
for a in A[1:]:
    e=out['effects'][a]
    for k,ms,field in [('net',C,'net'),('nullNet',['null'],'net'),('early',C[1:],'early'),('dropoutEarly',['dropout'],'early'),*[(k,C,k) for k in ('alive','low','nodes','fraction')]]:
        check(a,ms,field,e[k])
d=out['effects']['direct']; s=out['effects']['shamGate']; f=s['fraction']
assert out['gates']==dict(ledger=physical,matchedScout=common,viability=viable,
    engagesInDropout=all(st.mean(value(ix[x,l,'dropout','cueGate'],'fraction') for x in S)>.05 for l in L),
    shamFrequencyComparable=f['lo']>-.10 and f['hi']<.10,beatsDirectNet=d['net']['lo']>0,beatsShamNet=s['net']['lo']>0,
    recoveryInDropout=d['dropoutEarly']['lo']>0,conservativeNull=d['nullNet']['lo']>-.005,
    safety=d['alive']['lo']>-.05 and d['low']['hi']<5,lessPlannerWork=out['effects']['integrated']['nodes']['hi']<0)
assert out['qualifiesWithinBridge']==all(out['gates'].values()) and not out['promotion'] and not out['originalEcologyTested']
print('2560 ledgers,',sum(r['alive'] for r in rows),'survived; 32 paired intervals and 11 gates recomputed')
