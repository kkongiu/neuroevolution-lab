"""Recompute the archived LIFE156 summary and causal ledger invariants."""
import itertools, json, math, statistics
from pathlib import Path
p=Path(__file__).parent
rows=json.loads((p/'worlds.json').read_text())
ref=json.loads((p/'summary.json').read_text())
N=3072
keys={(r['seed'],r['profile'],r['cost']) for r in rows}
assert len(rows)==len(keys)==384 and keys==set(itertools.product(range(172000,172064),['null','burst'],[15,30,45]))
tapes={}
for r in rows:
    k=(r['seed'],r['profile'])
    sha=r['maskSha256']; assert len(sha)==64 and int(sha,16)>=0
    assert tapes.setdefault(k,sha)==sha
    for name in ('visible','hidden','timeRamp','oracle'):
        a=r[name]; assert isinstance(a['live'],int) and a['live']==(a['life']==N)
        assert 0<=a['life']<=r['oracle']['life']<=N
        if a['live']: assert 0<a['energy']<=r['oracle']['energy']<=5000
        if name!='oracle':
            assert a['steps']==a['life']+int(not a['live'])
            assert a['live'] or a['energy']<=0
        if name in ('visible','hidden'):
            assert 0<=a['residual']<=3 and 0<=a['moves']<=a['steps'] and 0<=a['food']<=a['steps']
            assert 3+a['offers']==a['food']+a['waste']+a['residual']
            assert a['energy']==2700+110*a['food']-40*a['steps']-r['cost']*a['moves']-a['overflow']
def ci(x):
    m=statistics.mean(x); w=1.998340542520741*statistics.stdev(x)/8
    return dict(mean=m,lo=m-w,hi=m+w)
for key, wanted in ref['cells'].items():
    rr=[r for r in rows if f"{r['profile']}/{r['cost']}"==key]; assert len(rr)==64
    for n in ('visible','hidden','timeRamp','oracle'):
        assert wanted[n]==dict(survivors=sum(r[n]['live'] for r in rr),meanLife=statistics.mean(r[n]['life'] for r in rr))
    for label,metric,divisor in [('survivalDiff','live',1),('lifetimeFractionDiff','life',N)]:
        got=ci([(r['visible'][metric]-r['hidden'][metric])/divisor for r in rr])
        assert all(math.isclose(got[x],wanted[label][x],abs_tol=1e-12,rel_tol=0) for x in got)
assert len(ref['cells'])==6 and ref['worlds']==len(rows) and ref['horizon']==N and not ref['promotion']
g=ref['cells']['burst/45']
gates=[g['visible']['survivors']>=32,g['survivalDiff']['lo']>0,g['lifetimeFractionDiff']['lo']>0]
assert gates==ref['gates']==[True,True,True] and ref['decision']=='visible_policy_useful_in_primary_cell'
print(json.dumps(dict(worlds=len(rows),causal_ledgers=2*len(rows),matched_seed_profile_hashes=len(tapes),cells=6,intervals=12,gates=gates,primary=g),indent=2))
