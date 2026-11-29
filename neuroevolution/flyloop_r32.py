"""Long horizon free evolution; no fitness ranking or replenishment."""
import argparse,json
from pathlib import Path
from neuroevolution import flyloop_r31a as ledger, flyloop_r31b as replay

def run(seed, env, interval, horizon, out):
    with Path(out).open('x') as f:
        for arm in ('off','rare'):
            r,l = ledger.episode(seed,env,interval,arm,1,horizon,live_limit=48)
            line=json.dumps(l,allow_nan=False)
            replay.replay(json.loads(line))
            f.write(line+'\n');f.flush()
            print(json.dumps(dict(seed=seed,env=env,interval=interval,arm=arm,
                seconds=r['seconds'],reason=r['reason'],births=len(r['births']),
                deaths=len(r['deaths']),alive=r['alive'],peak=r['peak'],
                max_generation=r['max_generation'],variants=len(r['variants']),
                surviving_variants=r['surviving_variants'],meals=r['meals'],
                blocked_births=r['blocked_births'])),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--env',type=int,required=True)
    p.add_argument('--interval',type=int,default=2)
    p.add_argument('--horizon',type=int,default=86400)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    run(a.seed,a.env,a.interval,a.horizon,a.out)
