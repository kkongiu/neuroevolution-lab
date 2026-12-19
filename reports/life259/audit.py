import json,itertools,statistics as st,math
from collections import defaultdict
s=json.load(open('summary.json'));rs=json.load(open('worlds.json'));idx={(r['seed'],r['world']):r for r in rs}
assert len(rs)==len(idx)==24 and set(idx)==set(itertools.product(range(299100,299112),(55501,55529)))
a=defaultdict(list)
out=[]
for k,r in idx.items():
 g=r['arms'];assert set(g)=={'local','bounded','coarse'}
 for x in g.values():
  assert all(x[n]==g['local'][n] for n in ('pulses','founders','scheduled_food_units'))
  assert sum(row['meals'] for row in x['records'])==x['meals']<=x['supplied']<=x['scheduled_food_units']==len(x['pulses'])*3
  assert x['alive']==sum(row['alive'] for row in x['records'])
  assert math.isclose(x['energy'],sum(row['energy'] for row in x['records']),abs_tol=1e-6)
  for y in x['records']:assert math.isclose(y['energy'],90+y['gain']-y['cost'],abs_tol=1e-6)
  assert x['min_final']==min(row['energy'] if row['alive'] else 0 for row in x['records'])
  assert x['balanced']==(x['reason']=='horizon' and x['seconds']==720 and x['alive']==2 and x['min_final']>=90-1e-6)
  assert set(x['offers'])<={'A-0','A-1'} and 0<=sum(x['offers'].values())<=28800
 for t,b in (('bounded','local'),('coarse','local'),('coarse','bounded')):
  x,y=g[t],g[b]
  for m,v in [('min_reserve',x['min_final']-y['min_final']),('meals',x['meals']-y['meals']),('net',x['energy']-y['energy']),('alive',int(x['alive']==2)-int(y['alive']==2)),('gain',x['gain']-y['gain']),('cost',x['cost']-y['cost'])]:a[t,b,m,k[0]].append(v)
 out.append(dict(seed=k[0],world=k[1],arms={n:{h:x[h] for h in ('energy','records','meals','alive','seconds','balanced','tail_neutral','min_final','supplied','scheduled_food_units','offers')} for n,x in g.items()}))
for t,b in (('bounded','local'),('coarse','local'),('coarse','bounded')):
 e=s['effects'][f'{t}/{b}']
 for m in ('min_reserve','meals','net','alive','gain','cost'):
  v=[st.mean(a[t,b,m,k]) for k in range(299100,299112)]; mean=st.mean(v); h=2.200985*st.stdev(v)/math.sqrt(12)
  assert v==e[m]['by_seed'] and all(abs(e[m][k]-x)<1e-10 for k,x in [('mean',mean),('low',mean-h),('high',mean+h)])
for b in ('local','bounded','coarse'):
 g=[r['arms'][b] for r in rs]
 assert s['cells'][b]==dict(episodes=len(g),both_alive=sum(x['alive']==2 for x in g),
    both_neutral=sum(x['balanced'] for x in g),tail_neutral=sum(x['tail_neutral'] for x in g),
    net_mean=st.mean(x['energy']-180 for x in g),offered=sum(bool(x['offers']) for x in g),
    total_offers=sum(sum(x['offers'].values()) for x in g),offered_seeds=len({r['seed'] for r in rs if r['arms'][b]['offers']}))
def ok(e):
 return e['min_reserve']['mean']>=10 and e['min_reserve']['low']>0 and e['meals']['low']>0 and e['net']['low']>=-2 and e['alive']['low']>=-.05
ni=s['effects']['coarse/bounded']
expected=all(ok(s['effects'][f'{b}/local']) for b in ('coarse','bounded')) and all(ni[k]['low']>=v for k,v in [('min_reserve',-5),('meals',-.25),('net',-2),('alive',-.05)]) and min(s['cells'][b]['offered_seeds'] for b in ('coarse','bounded'))>=10
assert s['gate']==expected and not s['promotion']
open('compact.json','w').write(json.dumps(out,separators=(',',':'))+'\n')
print('24 blocks, 72 ledgers and three strata verified')
