"""BAI-LIFE03: near-readout transfer; reuse exact LIFE01 ecology and statistics."""
import argparse
import json
from pathlib import Path
import subprocess
from neuroevolution import bai_life01 as pilot

SEALED=tuple(range(42421,42429))
class NearBridge(pilot.Bridge):
    def __enter__(self):
        worker=Path(__file__).with_name("bai_fly_worker_near.js")
        self.p=subprocess.Popen(["node",str(worker)],stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE,text=True,bufsize=1)
        return self

if __name__=="__main__":
    pilot.Bridge=NearBridge
    pilot.SEALED=SEALED
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int)
    p.add_argument("--seconds",type=int)
    p.add_argument("--aggregate")
    p.add_argument("--out",required=True)
    a=p.parse_args()
    if a.aggregate:
        result=pilot.aggregate(a.aggregate)
        print("BAI_LIFE03_SUMMARY "+json.dumps({k:v for k,v in result.items() if k!="rows"}),flush=True)
    else:
        assert (a.seed,a.seconds)==(42420,20) or (a.seed in SEALED and a.seconds==120)
        result=pilot.compare(a.seed,a.seconds)
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2,allow_nan=False))
