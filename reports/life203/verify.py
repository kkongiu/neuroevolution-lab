import json, statistics as st, zipfile
from pathlib import Path
with zipfile.ZipFile(Path(__file__).with_name('source.zip')) as z:
    rows=json.loads(z.read('world-ledgers.json'))
    out=json.loads(z.read('summary.json'))
L=['shelf','fork']; C=['novelStable','doubleShift','dropout']; M=C+['null']; S=range(243000,243064)
A=['direct','directNoCue','integrated','withoutCue']
ix={(r['seed'],r['layout'],r['mode'],r['arm']):r for r in rows}
assert len(rows)==len(ix)==2048 and all((s,l,m,a) in ix for s in S for l in L for m in M for a in A)
common=all(r['warm']['energy']>0 and r['warm']==ix[s,l,m,'direct']['warm'] for (s,l,m,a),r in ix.items())
physical=all(abs(44+12*r['food']-r['spend']-r['loss']-r['energy'])<1e-7 and 0<=r['maxStep']<=1+1e-8 for r in rows)
viable=all(sum(ix[s,l,m,a]['alive'] for s in S)>=56 for l in L for m in M for a in A)
cueoff=all(r['cues']==0 for r in rows if r['arm'] in ('directNoCue','withoutCue'))
W={'interaction':[-1,1,1,-1],'planWithCue':[-1,0,1,0],'planWithoutCue':[0,-1,0,1],'cueDirect':[1,-1,0,0],'cuePlan':[0,0,1,-1]}
def check(w,ms,k,stored):
    d=[st.mean(sum(v*ix[s,l,m,a][k] for a,v in zip(A,w)) for l in L for m in ms) for s in S]
    mu=st.mean(d); h=1.998341*st.stdev(d)/8
    assert all(abs(stored[t]-v)<1e-11 for t,v in zip(('mean','lo','hi'),(mu,mu-h,mu+h)))
for name,w in W.items():
    e=out['effects'][name]
    for k,ms,field in [('net',C,'net'),('nullNet',['null'],'net'),('early',C[1:],'early'),*[(k,C,k) for k in ('alive','low','nodes')]]:
        check(w,ms,field,e[k])
    for m in M: check(w,[m],'net',e['byRegime'][m])
cue=out['effects']['interaction']['nullNet']
assert out['gates']==dict(ledger=physical,matchedScout=common,allArmsViable=viable,cueOffTelemetry=cueoff,nullInteractionNI=cue['lo']>-.025 and cue['hi']<.025)
assert not out['promotion'] and not out['originalEcologyTested']
print('2048 distinct ledgers,',sum(r['alive'] for r in rows),'survived; 50 paired intervals and 5 gates recomputed')
