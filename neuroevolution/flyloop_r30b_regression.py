"""Compare the control runs to the corresponding immutable R30A4 results."""
import argparse,json
from pathlib import Path

def verify(baseline,current):
    base=json.loads(Path(baseline).read_text())
    rows=json.loads(Path(current).read_text())
    old={(r['seed'],r['env'],r['interval']):r for r in base if r['mode']=='pheromone'}
    n=0
    extra={'arm','rep','variants','carrier_tags','mutated_births','transmitted_variants','surviving_variants','living_carriers'}
    for r in rows:
        if r['arm']!='off':continue
        expected=old[r['seed'],r['env'],r['interval']]
        for key,value in r.items():
            if key not in extra:assert key in expected and expected[key]==value,(r['seed'],r['env'],r['interval'],key)
        n+=1
    assert n==12
    return n

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--baseline',required=True);p.add_argument('--current',required=True);a=p.parse_args()
    print('Exact R30A4 control matches:',verify(a.baseline,a.current))
