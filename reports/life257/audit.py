import json,itertools,statistics as st,math
from collections import defaultdict
s=json.load(open('summary.json'));rs=json.load(open('worlds.json'));idx={(r['seed'],r['world'],r['dose']):r for r in rs}
assert len(rs)==len(idx)==48 and set(idx)==set(itertools.product(range(297100,297112),(55307,55331),(3,9)))
a=defaultdict(list)
out=[]
for k,r in idx.items():
 g=r['arms'];assert set(g)=={'native','local','witness'}
 for x in g.values():
  assert all(x[n]==g['native'][n] for n in ('pulses','founders','scheduled_food_units'))
  assert sum(row['meals'] for row in x['records'])==x['meals']<=x['supplied']<=x['scheduled_food_units']==len(x['pulses'])*k[2]
  assert x['alive']==sum(row['alive'] for row in x['records'])
  assert math.isclose(x['energy'],sum(row['energy'] for row in x['records']),abs_tol=1e-6)
  for y in x['records']:assert math.isclose(y['energy'],90+y['gain']-y['cost'],abs_tol=1e-6)
  assert x['min_final']==min(row['energy'] if row['alive'] else 0 for row in x['records'])
  assert x['balanced']==(x['reason']=='horizon' and x['seconds']==720 and x['alive']==2 and x['min_final']>=90-1e-6)
  if x['tail_neutral']:
   assert x['balanced'] and len([z for z in x['minutes'] if z['time']>=540])>=3
   assert all(len(z['energy'])==2 and min(z['energy'].values())>=90-1e-6 for z in x['minutes'] if z['time']>=540)
 for b in ('native','local'):
  x,y=g['witness'],g[b]
  for m,v in [('min_reserve',x['min_final']-y['min_final']),('meals',x['meals']-y['meals']),('both_neutral',int(x['balanced'])-int(y['balanced'])),('both_alive',int(x['alive']==2)-int(y['alive']==2))]:a[k[2],b,m,k[0]].append(v)
 out.append(dict(seed=k[0],world=k[1],dose=k[2],arms={n:{h:x[h] for h in ('energy','records','meals','alive','seconds','balanced','tail_neutral','min_final','supplied','scheduled_food_units')} for n,x in g.items()}))
for d,b in itertools.product((3,9),('native','local')):
 e=s['effects'][f'{d}/{b}']
 for m in ('min_reserve','meals','both_neutral','both_alive'):
  v=[st.mean(a[d,b,m,k]) for k in range(297100,297112)]; mean=st.mean(v); h=2.200985*st.stdev(v)/math.sqrt(12)
  assert v==e[m]['by_seed'] and all(abs(e[m][k]-x)<1e-10 for k,x in [('mean',mean),('low',mean-h),('high',mean+h)])
 assert e['access_signal']==(e['min_reserve']['mean']>=10 and e['min_reserve']['low']>0 and e['meals']['low']>0 and e['both_alive']['low']>=-.05)
for d,b in itertools.product((3,9),('native','local','witness')):
 g=[r['arms'][b] for r in rs if r['dose']==d]
 assert s['cells'][f'{d}/{b}']==dict(episodes=len(g),both_alive=sum(x['alive']==2 for x in g),both_neutral=sum(x['balanced'] for x in g),tail_neutral=sum(x['tail_neutral'] for x in g),net_mean=st.mean(x['energy']-180 for x in g))
open('compact.json','w').write(json.dumps(out,separators=(',',':'))+'\n')
print('48 triples and six strata verified')
