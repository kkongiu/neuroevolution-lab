import json, statistics as st, zipfile
from pathlib import Path
with zipfile.ZipFile(Path(__file__).with_name('source.zip')) as z:
    rows=json.loads(z.read('world-ledgers.json'))
    out=json.loads(z.read('summary.json'))
L=['shelf','fork']; C=['novelStable','doubleShift','dropout']; M=C+['null']; S=range(242000,242064)
A=['direct','directFrozen','directFixed','directNoCue','directNoValuation','integrated','oldest']
ix={(r['seed'],r['layout'],r['mode'],r['arm']):r for r in rows}
assert len(rows)==len(ix)==3584 and all((s,l,m,a) in ix for s in S for l in L for m in M for a in A)
common=all(r['warm']['energy']>0 and r['warm']==ix[s,l,m,'oldest']['warm'] for (s,l,m,a),r in ix.items())
physical=all(abs(44+12*r['food']-r['spend']-r['loss']-r['energy'])<1e-7 and 0<=r['maxStep']<=1+1e-8 for r in rows)
viable=all(sum(ix[s,l,m,a]['alive'] for s in S)>=56 for l in L for m in M for a in A[:5])
assert all(r['cues']==0 for r in rows if r['arm']=='directNoCue')
assert all(r['planned']==0 for r in rows if r['arm']=='directNoValuation')
def check(a,ms,k,stored):
    d=[st.mean(ix[s,l,m,'direct'][k]-ix[s,l,m,a][k] for l in L for m in ms) for s in S]
    mu=st.mean(d); h=1.998341*st.stdev(d)/8
    assert all(abs(stored[t]-v)<1e-10 for t,v in zip(('mean','lo','hi'),(mu,mu-h,mu+h)))
for a in A[1:]:
    e=out['effects'][a]
    for k,ms,field in [('net',C,'net'),('nullNet',['null'],'net'),('early',C[1:],'early'),*[(k,C,k) for k in ('alive','low','steps','empty','nodes')]]:
        check(a,ms,field,e[k])
    for m in M: check(a,[m],'net',e['byRegime'][m])
cue=out['effects']['directNoCue']['nullNet']
assert out['gates']==dict(ledger=physical,matchedScout=common,viableDirectAndAblations=viable,cuePlacebo=cue['lo']>-.025 and cue['hi']<.025)
assert not out['promotion'] and not out['originalEcologyTested']
print('3584 distinct ledgers,',sum(r['alive'] for r in rows),'survived; 72 paired intervals and 4 gates recomputed')
