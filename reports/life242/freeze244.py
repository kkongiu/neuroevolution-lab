"""Generate frozen sufficient statistics from verified LIFE242 fit rows."""
import json, math, random, sys
from collections import Counter, defaultdict
from pathlib import Path
src=Path(sys.argv[1])
fit=json.loads((src/'fit.json').read_text())
assert len(fit)==576 and {x['seed'] for x in fit}==set(range(282000,282012))
keys=defaultdict(list)
for r in fit:
 k=(r['arm'],r['t'],math.floor(r['reserve']/20),(r['trend']>3)-(r['trend']<-3))
 keys[k].append((r['contacts10']>0,r['y']))
rows=[];rng=random.Random(242009)
for k,vs in sorted(keys.items()):
 bits=[b for b,_ in vs];rng.shuffle(bits)
 ends=[y for _,y in vs]
 n=[sum(b==s for b,_ in vs) for s in (False,True)]
 obs=[sum(y for b,y in vs if b==s) for s in (False,True)]
 sham=[sum(y for b,y in zip(bits,ends,strict=True) if b==s) for s in (False,True)]
 rows.append([*k,n,obs,sham])
assert sum(sum(x[-3]) for x in rows)==len(fit)
print(json.dumps(dict(fit_windows=len(fit),fit_events=sum(r['y'] for r in fit),cells=rows),separators=(',',':')))
