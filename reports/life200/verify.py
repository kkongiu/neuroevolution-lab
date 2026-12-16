"""Recompute the preregistered LIFE200 effects directly from the archived ledgers."""
import json, statistics as st
from pathlib import Path
p=Path(__file__).parent
rows=json.loads((p/'world-ledgers.json').read_text())
summary=json.loads((p/'summary.json').read_text())
ix={(r['seed'],r['layout'],r['mode'],r['arm']):r for r in rows}
assert len(rows)==len(ix)==5120
for (s,l,m,a),r in ix.items():
    assert abs(44+12*r['food']-r['spend']-r['loss']-r['energy'])<1e-7
    assert r['maxStep']<=1+1e-8 and r['alive']
    assert r['warm']==ix[s,l,m,'oldest']['warm']
L=['shelf','fork']; C=['novelStable','doubleShift','dropout']; M=C[1:]
def check(name,ms,a,b,k='net'):
    x=[st.mean(ix[s,l,m,a][k]-ix[s,l,m,b][k] for m in ms for l in L) for s in range(240000,240064)]
    mu=st.mean(x);h=1.998341*st.stdev(x)/8
    for z,v in zip(('mean','lo','hi'),(mu,mu-h,mu+h)):
        assert abs(summary['effects'][name][z]-v)<1e-12
for name,b in (('integratedVsDirect','direct'),('integratedVsOldest','oldest'),('reserveNet','withoutReserve'),('integratedVsNoCue','withoutCue'),('integratedVsNoMemory','withoutMemory')):
    check(name,C,'integrated',b)
check('integratedVsNoReserve',C,'integrated','withoutReserve','low')
check('survivalVsDirect',C,'integrated','direct','alive')
check('stressVsDirect',C,'integrated','direct','low')
check('nullVsOldest',['null'],'integrated','oldest')
check('earlyIntegratedVsDirect',M,'integrated','direct','early')
check('earlyDirectVsFrozen',M,'direct','directFrozen','early')
check('directVsFrozen',M,'direct','directFrozen')
check('directVsFixed',C,'direct','directFixed')
check('directVsNoCue',C,'direct','directNoCue')
check('oracleVsDirect',C,'oracle','direct')
e=summary['effects']
assert summary['gates']==dict(
 ledgerSpeed=True,commonWarmup=True,viability=True,
 beatsDirect=e['integratedVsDirect']['lo']>0,beatsOldest=e['integratedVsOldest']['lo']>0,
 recovery=e['earlyIntegratedVsDirect']['lo']>0,usefulCue=e['integratedVsNoCue']['lo']>0,
 usefulMemory=e['integratedVsNoMemory']['lo']>0,
 reserveSafe=e['integratedVsNoReserve']['hi']<0 and e['reserveNet']['lo']>-.05,
 noSafetyRegression=e['survivalVsDirect']['lo']>-.05 and e['stressVsDirect']['hi']<5,
 nullNI=e['nullVsOldest']['lo']>-.05)
assert sum(summary['gates'].values())==7 and not summary['qualifiesWithinBridge'] and not summary['promotion']
print('LIFE200: 5120 unique ledgers, all survived, 15 paired intervals, 7/11 gates')
