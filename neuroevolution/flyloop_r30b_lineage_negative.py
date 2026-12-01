import copy
import json
import sys
from neuroevolution.flyloop_r30b_lineage_gate import audit

def run(payload):
    audit(payload,"negative-test")
    cases = [
        ("missing parent", "invalid parents or birth order"),
        ("duplicate organism", "duplicate organism"),
        ("generation", "generation mismatch"),
        ("birth time", "birth time mismatch"),
        ("wrong inheritance", "inherited variant tags mismatch"),
        ("hash", "genome hash mismatch"),
        ("cycle", "invalid parents or birth order"),
        ("missing birth", "missing birth"),
        ("invented mutation", "variant registry mismatch"),
    ]
    for i,(name,expected) in enumerate(cases):
        p=copy.deepcopy(payload)
        r=next(r for r in p["rows"] if r["births"])
        birth=r["births"][-1]
        child=birth["child"]
        o=next(o for o in r["records"] if o["id"]==child)
        if i==0: birth["event"]["parents"][0]="missing-parent"
        elif i==1: r["records"].append(copy.deepcopy(o))
        elif i==2: o["generation"]+=1
        elif i==3: o["born"]=-1; birth["time"]=-1
        elif i==4:
            r=next(r for r in p["rows"] if any(v["transmitted"]>0 for v in r["variants"].values()))
            v=next(v for v in r["variants"].values() if v["transmitted"]>0)
            k=next(k for k in v["carrier_ids"] if k!=v["origin"])
            del r["carrier_tags"][k][v["locus"]]
        elif i==5: o["genome"]="corrupted"
        elif i==6: birth["event"]["parents"][0]=child
        elif i==7: r["births"].pop()
        elif i==8: r["variants"]["invented"]={}
        try:
            audit(p,"negative-test")
        except ValueError as exc:
            if str(exc)!=expected:
                raise AssertionError(f"{name}: unexpected rejection {exc}") from exc
            print(f"PASS {name}: {exc}")
        else:
            raise AssertionError(f"{name}: corruption accepted")
    audit(payload,"negative-test")
    print("9/9 corruptions rejected; original accepted")

if __name__=="__main__":
    with open(sys.argv[1]) as f:
        run(json.load(f))
