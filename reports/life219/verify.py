import json,sys,math,statistics as st
from pathlib import Path
p=Path(sys.argv[1]); d=json.loads((p/'summary.json').read_text())
rows=json.loads((p/'world-ledgers.json').read_text())
ix={(r['seed'],r['env'],r['condition'],r['arm']):r for r in rows}
ss=range(259000,259016); es=(48611,48713); cs=('flicker','burst'); bs=('native','short','recall','relative','reverse')
assert len(rows)==len(ix)==320 and set(ix)=={(s,e,c,b) for s in ss for e in es for c in cs for b in bs}
f=dict(eff=lambda r:r['gain']/r['cost'],net=lambda r:r['gain']-r['cost'],survival=lambda r:r['alive']/2,
 contact=lambda r:r['contacts']+r['wall'],peer_ticks=lambda r:r['contacts'],wall=lambda r:r['wall'],
 peer_onsets=lambda r:r['peer_onsets'],meals=lambda r:r['meals'],recalls=lambda r:r['recalls'])
def close(x,y): assert math.isclose(x,y,abs_tol=1e-10),(x,y)
def physical(r):return {k:v for k,v in r.items() if k not in ('arm','recalls','decisions')}
for r in rows:
 close(180-r['cost']+r['gain'],r['energy']);close(sum(a['energy'] for a in r['records']),r['energy'])
 assert r['alive']==sum(a['alive'] for a in r['records'])
 assert r['meals']==sum(a['meals'] for a in r['records'])<=r['supplied']<=r['scheduled_food_units']
 assert 0<=r['peer_onsets']<=r['contacts'] and r['decisions']>0
 assert r['pulses']==ix[r['seed'],r['env'],'flicker','native']['pulses']
 if r['arm']=='native':assert r['recalls']==0
assert sum(r['decisions'] for r in rows)==d['compute']['decisions']
for c in cs:
 for k,fn in f.items():
  for b in bs:close(d['means'][c][b][k],st.mean(fn(ix[s,e,c,b]) for s in ss for e in es))
  for b in ('native','short','relative','reverse'):
   vals=[st.mean(fn(ix[s,e,c,'recall'])-fn(ix[s,e,c,b]) for e in es) for s in ss]
   m=st.mean(vals);h=2.131450*st.stdev(vals)/4
   for key,v in zip(('mean','lo','hi'),(m,m-h,m+h)):close(d['effects'][c][b][k][key],v)
expose={b:sum(ix[s,e,'flicker',b]['recalls']>0 for s in ss for e in es) for b in ('recall','relative','reverse')}
assert expose==d['exposure']==dict(recall=32,relative=32,reverse=32)
b=d['effects']['flicker']
assert d['gates']==dict(grid=True,conservation=True,schedule=True,bounded=True,
 exposed=min(expose.values())==32,**{'beats_'+arm:b[arm]['eff']['lo']>0 for arm in ('native','relative','reverse')},
 survival=b['native']['survival']['lo']>-.05,contact=b['native']['contact']['hi']<5)
print('320 ledgers, 90 means, 72 paired intervals; 8/10 independently verified.')
