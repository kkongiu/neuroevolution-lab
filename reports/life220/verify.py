"""Recompute the holdout from its original CI ledgers; no simulator imports."""
import json, math, statistics as st, sys
from pathlib import Path
p=Path(sys.argv[1])
d=json.loads((p/'summary.json').read_text())
rows=json.loads((p/'world-ledgers.json').read_text())
ss=range(260000,260016); es=(48200,48919,49031)
cs=('flicker','burst'); arms=('native','short','relative','bandit','recall')
ix={(r['seed'],r['env'],r['condition'],r['arm']):r for r in rows}
assert d['stage']==220 and d['horizon']==120 and d['records']==len(rows)==len(ix)==480
assert set(ix)=={(s,e,c,a) for s in ss for e in es for c in cs for a in arms}
def same(x,y): assert math.isclose(x,y,abs_tol=1e-10),(x,y)
for r in rows:
 s,e,c,a=(r[k] for k in ('seed','env','condition','arm'))
 assert r['seconds']==120 and r['reason']=='horizon' and len(r['trace'])==120
 assert 0<r['cost'] and 0<=r['peer_onsets']<=r['contacts'] and r['wall']>=0
 assert len(r['records'])==2 and all(not x['parents'] for x in r['records'])
 assert all(t['births']==0 for t in r['trace'])
 for k in ('cost','gain','energy','meals','alive'):
  same(r[k],sum(x[k] for x in r['records']))
 same(r['energy'],180+r['gain']-r['cost'])
 assert r['meals']<=r['supplied']<=r['scheduled_food_units']
 assert r['pulses']==ix[s,e,'flicker','native']['pulses']
 assert sorted({tuple(t[1]) for t in r['pulses']})==[tuple(x) for x in d['geometry'][str(e)]]
 assert ('updates' in r)==('assignments' in r)==(a=='bandit')
 assert r['decisions']==1200
assert len({tuple(map(tuple,g)) for g in d['geometry'].values()})==3
assert d['compute']['decisions']==sum(r['decisions'] for r in rows)==576000
def stats(v,b):
 m=st.mean(v);w=2.131450*st.stdev(v)/4
 for k,x in zip(('mean','lo','hi'),(m,m-w,m+w)):same(b[k],x)
 return m,m-w,m+w
def vec(r): return (r['gain']/r['cost'],r['gain']-r['cost'],r['alive']/2,
   r['contacts']+r['wall'],r['wall'],r['contacts'],r['peer_onsets'],r['meals'])
metrics=('eff','net','survival','contact','wall','peer_ticks','peer_onsets','meals')
g=dict(grid=True,conservation=True,schedule=True,geometry=True)
for c in cs:
 value=lambda s,e,a,i:vec(ix[s,e,c,a])[i]
 avg=lambda s,a,i:sum(value(s,e,a,i) for e in es[1:])/2
 checks={}
 for i,k in enumerate(metrics):
  for e in es:
   for a in arms:same(d['means'][c][str(e)][a][k],st.mean(value(s,e,a,i) for s in ss))
  for a in arms[:-1]:
   stats([avg(s,'recall',i)-avg(s,a,i) for s in ss],d['effects'][c][a][k])
  if k in d['absolute'][c]:stats([avg(s,'recall',i) for s in ss],d['absolute'][c][k])
 for a in arms[:-1]:
  _,lo,_=stats([avg(s,'recall',0)-1.05*avg(s,a,0) for s in ss],d['effects'][c][a]['margin_eff'])
  checks['beats_'+a]=lo>0
 _,lo,_=stats([avg(s,'recall',0)-.85*value(s,es[0],'recall',0) for s in ss],d['retention'][c])
 checks.update(retention=lo>0,survival=d['absolute'][c]['survival']['mean']>=.95 and d['effects'][c]['native']['survival']['lo']>-.05,contact=d['effects'][c]['native']['contact']['hi']<5,net=d['absolute'][c]['net']['lo']>0)
 g[c]=checks
assert g==d['gates'] and not d['promotion'] and not d['wasted_exploration_measured']
print('480 ledgers, 576000 decisions, 240 means, 72 contrasts, 2 retention and 8 absolute intervals; 8/20 gates verified.')
