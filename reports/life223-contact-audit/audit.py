import gzip,json,itertools,math
from collections import Counter
s=json.load(open('summary.json'))
seen=set(); n=0
with gzip.open('ticks.jsonl.gz','rt') as f:
 for inp, run in itertools.zip_longest(f,s['runs']):
  assert inp and run
  x=json.loads(inp); key=tuple(x['key']); assert key not in seen and x['key']==run['key']; seen.add(key)
  sums={}; keys=set()
  for t,i,d,p,w,c,r,wo,co,f,g,m in x['rows']:
   assert (t,i) not in keys;keys.add((t,i))
   k='both' if w and c else 'wall' if w else 'peer' if c else 'meal' if m else 'no_meal_food_present' if f else 'no_meal_food_absent'
   sums.setdefault(k,Counter()).update(ticks=1,debit=d,gain=g,path=p,realized=r,wall_onsets=wo,peer_onsets=co,meals=m,rollback_path=max(0,p-r) if c else 0)
  assert sums==run['categories']
  assert abs(sum(v['debit'] for v in sums.values())-run['ledger']['cost'])<1e-6
  assert abs(sum(v['gain'] for v in sums.values())-run['ledger']['gain'])<1e-6
  assert sum(v['ticks'] for k,v in sums.items() if k in ('peer','both'))==run['ledger']['contacts']
  n+=len(keys)
expected=set(itertools.product(range(263000,263012),(49157,49271),(5,12),('native','local')))
assert seen==expected
compact=[dict(key=r['key'],categories=r['categories'],reason=r['ledger']['reason'],balance=r['ledger']['balanced'], founders=[{k:p[k] for k in ('id','cost','gain','alive','energy','meals')} for p in r['ledger']['records']]) for r in s.pop('runs')]
s['verified_founder_ticks']=n
json.dump(s,open('verified-summary.json','w'),separators=(',',':'))
json.dump(compact,open('world-results.json','w'),separators=(',',':'))
print(n,len(compact))
