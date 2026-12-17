import json,sys,math,statistics as st
from pathlib import Path
p=Path(sys.argv[1]); d=json.loads((p/'summary.json').read_text())
rows=json.loads((p/'world-ledgers.json').read_text())
ix={(r['seed'],r['env'],r['condition'],r['arm']):r for r in rows}
ss=range(257000,257016); es=(48200,48301); cs=('flicker','burst'); bs=('native','short','recall','uniform','bandit')
assert len(rows)==len(ix)==320 and set(ix)=={(s,e,c,b) for s in ss for e in es for c in cs for b in bs}
f=dict(eff=lambda r:r['gain']/r['cost'],net=lambda r:r['gain']-r['cost'],survival=lambda r:r['alive']/2,
 contact=lambda r:r['contacts']+r['wall'],peer_ticks=lambda r:r['contacts'],wall=lambda r:r['wall'],
 peer_onsets=lambda r:r['peer_onsets'],meals=lambda r:r['meals'])
def close(x,y): assert math.isclose(x,y,abs_tol=1e-10),(x,y)
def physical(r):return {k:v for k,v in r.items() if k not in ('arm','recalls','decisions')}
for r in rows:
 close(180-r['cost']+r['gain'],r['energy']);close(sum(a['energy'] for a in r['records']),r['energy'])
 assert r['alive']==sum(a['alive'] for a in r['records'])
 assert r['meals']==sum(a['meals'] for a in r['records'])<=r['supplied']<=r['scheduled_food_units']
 assert 0<=r['peer_onsets']<=r['contacts'] and r['decisions']>0
 assert r['pulses']==ix[r['seed'],r['env'],'flicker','native']['pulses']
 if r['arm']!='bandit':assert r['updates']==0
assert sum(r['decisions'] for r in rows)==d['compute']['decisions']
for c in cs:
 for k,fn in f.items():
  for b in bs:close(d['means'][c][b][k],st.mean(fn(ix[s,e,c,b]) for s in ss for e in es))
  for b in bs[:-1]:
   vals=[st.mean(fn(ix[s,e,c,'bandit'])-fn(ix[s,e,c,b]) for e in es) for s in ss]
   m=st.mean(vals);h=2.131450*st.stdev(vals)/4
   for key,v in zip(('mean','lo','hi'),(m,m-h,m+h)):close(d['effects'][c][b][k][key],v)
learning=[r for r in rows if r['arm']=='bandit']
x=sum(r['updates']>0 for r in learning)
assign=[sum(r['assignments'][i] for r in learning) for i in range(3)]
assert x==d['exposure']==64 and assign==d['assignments'] and sum(r['updates'] for r in learning)==d['updates']
b=d['effects']['burst']
assert d['gates']==dict(grid=True,conservation=True,schedule=True,bounded=True,
 exposed=x==len(learning) and min(assign)>0,**{'beats_'+arm:b[arm]['eff']['lo']>0 for arm in bs[:-1]},
 survival=b['native']['survival']['lo']>-.05,contact=b['native']['contact']['hi']<5)
print('320 ledgers, 80 means, 64 paired intervals; 6/11 independently verified.')
