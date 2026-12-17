import json,itertools,math,statistics as st
from pathlib import Path
get=lambda n:json.loads(Path(n+'.json').read_text())
rows,old,summary=map(get,('world-results','paired','summary'))
tol=1e-8
close=lambda x,y:math.isclose(x,y,abs_tol=1e-7,rel_tol=1e-9)
seeds=range(270000,270012)
keys=['both','neutral','tail_nonnegative','neutral_and_tail']
groups={}
compact=[]
for x in rows:
 r=x['result']; ps=r['records']
 assert len(ps)==2 and len(set(p['id'] for p in ps))==2
 assert all(close(r[k],sum(p[k] for p in ps)) for k in ('gain','cost','energy'))
 assert r['alive']==sum(p['alive'] for p in ps)
 assert close(r['energy'],180+r['gain']-r['cost'])
 both=r['reason']=='horizon' and close(r['seconds'],720) and r['alive']==2
 neutral=both and all(p['energy']>=90-tol for p in ps)
 assert neutral==r['balanced']
 snap=next((v['energy'] for v in r['trace'] if close(v['time'],480)),{})
 tail=[p['energy']-snap[p['id']] for p in ps] if both else None
 ok=tail is not None and min(tail)>=-tol
 ep=dict(both=both,neutral=neutral,tail_nonnegative=ok,neutral_and_tail=neutral and ok,tail_changes=tail)
 assert ep==x['endpoint']
 n=round(min([r['seconds']]+[p['death'] for p in ps if p['death'] is not None])/.05)
 assert n==x['shared_ticks'] and 0<=r['contacts']<=2*n and close(x['contact_fraction'],r['contacts']/(2*n))
 k=tuple(r[t] for t in ('seed','world','dose','arm')); assert k not in groups;groups[k]=x
 compact.append({t:r[t] for t in ('seed','world','dose','arm','seconds','reason','gain','cost','energy','meals','contacts','records')}|{'endpoint':ep,'shared_ticks':n})
assert set(groups)==set(itertools.product(seeds,[50359,50513,50707],[5,12],['native','local']))
pairs=[]
for i in itertools.product(seeds,[50359,50513,50707],[5,12]):
 a,b=[groups[i+(arm,)] for arm in ('native','local')]
 ar,br=a['result'],b['result']
 for k in ['founders','pulses','scheduled_food_units']:
  assert ar[k]==br[k]
 p=dict(zip(('seed','world','dose'),i))
 p.update({k:int(b['endpoint'][k])-int(a['endpoint'][k]) for k in keys},
  net=(br['gain']-ar['gain'])-(br['cost']-ar['cost']),gain=br['gain']-ar['gain'],
  contacts=br['contacts']-ar['contacts'],contact_fraction=b['contact_fraction']-a['contact_fraction'])
 pairs.append(p)
assert all(all(close(p[k],q[k]) for k in p) for p,q in zip(pairs,old,strict=True))
for k in keys+['net','gain','contacts','contact_fraction']:
 v=[st.mean(p[k] for p in pairs if p['seed']==s) for s in seeds]
 m=st.mean(v); h=st.stdev(v)/len(v)**.5*2.200985
 assert all(close(summary['paired'][k][j], z) for j,z in zip(['mean','low','high'],[m,m-h,m+h]))
for scope in ('totals','cell'):
 for k,v in summary[scope].items():
  subset=[x for x in rows if (x['result']['arm'] if scope=='totals' else '/'.join(str(x['result'][a]) for a in ('world','dose','arm')))==k]
  assert v['episodes']==len(subset)
  assert all(v[t]==sum(x['endpoint'][t] for x in subset) for t in keys)
  assert close(v['mean_net'],st.mean(x['result']['gain']-x['result']['cost'] for x in subset))
  if scope=='cell': assert v['impossible_bound']==sum(x['result']['impossible_bound'] for x in subset)
p=summary['paired']
assert summary['gate']==dict(net=p['net']['low']>0,joint=p['neutral_and_tail']['low']>0,survival_ni=p['both']['low']>=-.05,intake_ni=p['gain']['low']>=-36,contact_rate_ni=p['contact_fraction']['high']<=.015)
Path('worlds.json').write_text(json.dumps(compact,separators=(',',':'))+'\n')
print('144 episodes, 288 ledgers, 72 pairs, 12 cells, 8 intervals, 5 gates: PASS')
