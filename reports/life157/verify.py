"""Recompute LIFE157 recorded ledgers, paired intervals and decision."""
import hashlib,itertools,json,math,statistics
from pathlib import Path
p=Path(__file__).parent
rows=json.loads((p/'worlds.json').read_text())
ref=json.loads((p/'summary.json').read_text())
N=3072
modes=dict(hidden=0,local=1,oneRemote=2,placebo=2,full=3)
assert len(rows)==len({(r['seed'],r['profile'],r['cost']) for r in rows})==384
assert {(r['seed'],r['profile'],r['cost']) for r in rows}==set(itertools.product(range(173000,173064),['null','burst'],[15,30,45]))
tapes={}
for r in rows:
    seed=r['seed']; stream=b''.join(hashlib.sha256(f'life157-remote/{seed}/{i}'.encode()).digest() for i in range(12))
    bits=bytes((v>>j)&1 for v in stream for j in range(8))
    assert hashlib.sha256(bits).hexdigest()==r['coinHash']
    pair=(r['targetHash'],r['donorHash'])
    assert all(len(s)==64 and int(s,16)>=0 for s in pair)
    assert tapes.setdefault((seed,r['profile']),pair)==pair
    o=r['oracle']
    for k in (*modes,'timeRamp','oracle'):
        a=r[k]
        assert a['live']==(a['life']==N) and 0<=a['life']<=o['life']<=N
        if a['live']: assert 0<a['energy']<=o['energy']<=5000
        if k!='oracle':
            assert a['steps']==a['life']+int(not a['live']) and (a['live'] or a['energy']<=0)
        if k in modes:
            assert a['readings']==modes[k]*a['steps'] and 0<=a['observedPositive']<=a['readings']
            assert a['remoteBits']==(a['steps'] if k in ('oneRemote','placebo') else 0)
            assert 0<=a['remoteCorrect']<=a['remoteBits']
            if k=='oneRemote': assert a['remoteCorrect']==a['remoteBits']
            assert 3+a['offers']==a['food']+a['waste']+a['residual']
            assert a['net']==110*a['food']-40*a['steps']-r['cost']*a['moves']
            assert a['energy']==2700+a['net']-a['overflow']
def ci(x):
    m=statistics.mean(x); w=1.998340542520741*statistics.stdev(x)/8
    return dict(mean=m,lo=m-w,hi=m+w)
def eq(x,y):
    if isinstance(x,dict): assert x.keys()==y.keys(); [eq(x[k],y[k]) for k in x]
    else: assert math.isclose(x,y,rel_tol=0,abs_tol=1e-12)
assert len(ref['cells'])==6 and ref['worlds']==384 and ref['horizon']==N and not ref['promotion']
for k,w in ref['cells'].items():
    rr=[r for r in rows if f"{r['profile']}/{r['cost']}"==k]; assert len(rr)==64
    for z in (*modes,'timeRamp','oracle'):
        a=[r[z] for r in rr]; got=dict(survivors=sum(x['live'] for x in a),meanLife=statistics.mean(x['life'] for x in a))
        if z in modes:got.update(meanNet=statistics.mean(x['net']/(100*N) for x in a),remoteAgreement=sum(x['remoteCorrect'] for x in a),remoteReadings=sum(x['remoteBits'] for x in a))
        eq(got,w['arms'][z])
    for name in ('local','placebo'):
        got=dict(onlyRemote=sum(r['oneRemote']['live'] and not r[name]['live'] for r in rr),onlyOther=sum(r[name]['live'] and not r['oneRemote']['live'] for r in rr))
        for metric,field,d in [('survival','live',1),('lifetime','life',N),('net','net',100*N)]:
            got[metric]=ci([(r['oneRemote'][field]-r[name][field])/d for r in rr])
        eq(got,w[name])
c=ref['cells']['burst/45']
gates=[c['arms']['full']['survivors']>=32,c['arms']['oneRemote']['survivors']>=32,c['local']['lifetime']['lo']>0,c['placebo']['lifetime']['lo']>0,c['local']['net']['lo']>-.05]
assert gates==ref['gates']==[True,False,True,True,True] and ref['decision']=='one_remote_did_not_clear_primary_gates'
print(json.dumps(dict(worlds=len(rows),causal_ledgers=len(rows)*len(modes),coin_streams=64,paired_intervals=36,gates=gates,primary=c),indent=2))
