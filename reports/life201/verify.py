import json, statistics as st, zipfile
from pathlib import Path
p=Path(__file__).parent
with zipfile.ZipFile(p/'source.zip') as z:
    rows=json.loads(z.read('world-ledgers.json'))
    out=json.loads(z.read('summary.json'))
L=['shelf','fork']; C=['novelStable','doubleShift','dropout']; S=range(241000,241064)
A=['direct','directFixed','directFrozen','directNoCue','oldest','integrated','oracle']
ix={(r['seed'],r['layout'],r['mode'],r['arm']):r for r in rows}
assert len(rows)==len(ix)==3584 and all((s,l,m,a) in ix for s in S for l in L for m in C+['null'] for a in A)
for (s,l,m,a),r in ix.items():
    assert abs(44+12*r['food']-r['spend']-r['loss']-r['energy'])<1e-7
    assert 0<=r['maxStep']<=1+1e-8 and r['alive']
    assert r['warm']['energy']>0 and r['warm']==ix[s,l,m,'oldest']['warm']
for a in A[1:]:
    for k,ms,field in [('net',C,'net'),('null',['null'],'net'),('early',C[1:],'early'),('survival',C,'alive'),('low',C,'low'),('distance',C,'steps'),('empty',C,'empty'),('nodes',C,'nodes')]:
        d=[st.mean(ix[s,l,m,'direct'][field]-ix[s,l,m,a][field] for l in L for m in ms) for s in S]
        mu=st.mean(d); h=1.998341*st.stdev(d)/8
        assert all(abs(out['effects'][a][k][t]-v)<1e-10 for t,v in zip(('mean','lo','hi'),(mu,mu-h,mu+h)))
assert len(out['gates'])==8 and all(out['gates'].values()) and out['passed'] and not out['promotion']
print('3584 distinct survived, shared warmup, 48 paired intervals and 8 gates')
