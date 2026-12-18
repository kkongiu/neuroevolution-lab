import json,collections,statistics,math,itertools
r=json.load(open('worlds.json'));s=json.load(open('summary.json'))
assert {(v['seed'],v['world'],v['arm']) for v in r}==set(itertools.product(range(295100,295112),(55103,55123,55163),('native','local'))) and len(r)==72
d=collections.defaultdict(lambda:collections.defaultdict(list));compact=[]
for v in r:
 a,b=v['cluster'],v['split']
 for k in ('founders','pulses','scheduled_food_units'):assert a[k]==b[k]
 vals=[]
 for x,n in [(a,1),(b,2)]:
  assert all(len(p)==5 and len(set(map(tuple,p)))==n for p in x['packets'])
  assert x['supplied']==5*len(x['packets'])==x['scheduled_food_units']
  c=collections.Counter(w for t,w in x['meal_events'] if 2400<=t<4800)
  counts=collections.Counter(w for t,w in x['meal_events'])
  assert sum(counts.values())==x['meals']<=x['supplied']
  assert sum(t['alive'] for t in x['records'])==x['alive']
  for t in x['records']:
   assert t['meals']==counts[t['id']]
   if t['alive']:assert abs(t['energy']-(90+t['gain']-t['cost']))<1e-6
  assert abs(sum(t['energy'] for t in x['records'] if t['alive'])-x['energy'])<1e-6
  m=min(c['A-0'],c['A-1'])
  vals.append(dict(late_min=m,late_both=int(m>0),total_meals=x['meals'],energy=x['energy'],both_live=int(x['alive']==2)))
 assert vals==[v['base'],v['test']]
 for k in vals[0]:d[k][v['seed']].append(vals[1][k]-vals[0][k])
 compact.append(dict(seed=v['seed'],world=v['world'],arm=v['arm'],cluster=vals[0],split=vals[1],ledger_cluster=a['records'],ledger_split=b['records'],food_units=a['supplied']))
for k,g in d.items():
 v=[statistics.mean(g[i]) for i in sorted(g)];m=statistics.mean(v);h=2.200985*statistics.stdev(v)/math.sqrt(12)
 assert all(abs(n-s['effects'][k][f])<1e-10 for f,n in [('mean',m),('low',m-h),('high',m+h)])
assert s['gate'] is False
open('compact.json','w').write(json.dumps(compact,separators=(',',':'))+'\n')
print('verified all 72 pairs')
