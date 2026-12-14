"""Recompute the original LIFE163 ledgers, all statistics and preregistered gates."""
import collections,itertools,json,math,statistics
from pathlib import Path
p=Path(__file__).parent
rows=json.loads((p/'worlds.json').read_text())
ref=json.loads((p/'summary.json').read_text())
N=3072
modes=('historyQ','historyH1','historyH3','historyH10','reactiveH10','memoryH10','fullH10','exactH10')
fields='life moves investments harvests uniqueEdges transitions qUpdates explores backups cpuWallMs'.split()
assert len(rows)==256
assert {(r['seed'],r['profile'],r['cost']) for r in rows}==set(itertools.product(range(179000,179064),['short','long'],[15,45]))
tapes={}; areas={}; draws={}; steps=0
for r in rows:
    hs=r['tapeHash']; assert len(hs)==64 and int(hs,16)>=0 and tapes.setdefault(r['seed'],hs)==hs
    assert set(r['arms'])==set(modes)
    for k,a in r['arms'].items():
        steps+=a['steps']
        assert 0<=a['life']<=a['steps']<=N and a['life']==a['steps']-1+a['live']
        assert a['live']==(a['energy']>0 and a['steps']==N)
        assert a['net']==a['food']-40*a['steps']-r['cost']*a['moves']
        assert a['energy']==2700+a['net']-a['overflow']<=5000
        assert abs(a['harvests']-a['investments'])<=1 and 0<=a['moves']<=a['steps']
        assert a['qUpdates']==(a['steps'] if k=='historyQ' else 0)
        assert a['uniqueEdges']<=a['steps'] and a['cpuWallMs']>=0
        assert areas.setdefault((r['seed'],r['profile']),a['initialState'])==a['initialState']
        if k=='exactH10':assert a['explores']==0
        else: assert draws.setdefault((r['seed'],a['steps']),a['explores'])==a['explores']
        if k not in ('exactH10','historyQ'):assert a['refreshes']==math.ceil(a['steps']/32)
def eq(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for k in x:eq(x[k],y[k])
    else:assert math.isclose(x,y,rel_tol=0,abs_tol=1e-12)
def ci(xs):
    m=statistics.mean(xs); d=1.998340542520741*statistics.stdev(xs)/8
    return dict(mean=m,lo=m-d,hi=m+d)
cells={}
for profile,cost in itertools.product(('short','long'),(15,45)):
    rr=[r['arms'] for r in rows if (r['profile'],r['cost'])==(profile,cost)]; assert len(rr)==64
    arm=lambda k:dict(survivors=sum(a[k]['live'] for a in rr),meanNet=statistics.mean(a[k]['net']/(100*N) for a in rr),
      **{f:statistics.mean(a[k][f] for a in rr) for f in fields+(['representations'] if k.startswith('history') else [])})
    names=dict(Reactive='reactiveH10',One='historyH1',Q='historyQ',Structural='memoryH10',Three='historyH3',Full='fullH10')
    cells[f'{profile}/{cost}']=dict(arms={k:arm(k) for k in modes},contrasts={
      'historyVs'+n:ci([(r['historyH10']['net']-r[k]['net'])/(100*N) for r in rr]) for n,k in names.items()})
eq(cells,ref['cells'])
c=cells['long/45']; a=c['arms']; s=c['contrasts']; g={
 'exactViable':a['exactH10']['survivors']/64>=.95,'historyViable':a['historyH10']['survivors']/64>=.95,
 **{k:s[k]['lo']>0 for k in ('historyVsReactive','historyVsOne','historyVsQ')},
 'historyVsStructural':s['historyVsStructural']['lo']>-.05}
assert g==ref['gates'] and ref['passed']==all(g.values()) and not ref['promotion'] and steps==ref['steps']
print(json.dumps(dict(worlds=len(rows),ledgers=8*len(rows),steps=steps,paired_intervals=24,gates=g,primary=c),indent=2))
