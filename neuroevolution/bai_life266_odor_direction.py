"""LIFE266: passive odor bearing, guards, and short-history audit; no policy edits."""
import argparse
from collections import Counter, defaultdict, deque
from itertools import product
import json
import math
from pathlib import Path
import statistics as st
from unittest.mock import patch

from neuroevolution import bai_life263_local_student as parent
from neuroevolution import bai_life265_low_opportunities as prior

SEEDS = range(306200, 306212)
WORLDS = (56507, 56539)
WINDOW = 1.
NEAR_ANGLE = 45.
T95 = {8:2.365,9:2.307,10:2.263,11:2.229,12:2.201}


def memory_bearing(history):
    if len(history) < 3:
        return None
    x = sum(math.cos(angle) for _,angle in history)
    y = sum(math.sin(angle) for _,angle in history)
    return math.atan2(y,x) if math.hypot(x,y) > 1e-8 else None


def error(angle, target):
    return abs(math.degrees(math.atan2(math.sin(angle-target),math.cos(angle-target))))


def evaluate(seed, world, seconds):
    rows, counts = defaultdict(list), Counter()
    histories = defaultdict(deque)
    open_windows = {}
    observed = {}
    base = parent.prior.BASE_AGENT
    original_decide, original_sense = base.decide, parent.sensor_state

    def decide(a, food, snapshot, t, mode):
        result = original_decide(a, food, snapshot, t, mode)
        body, key = a.w.body, a.individual.individual_id
        history = histories[key]
        while history and t-history[0][0] >= WINDOW-1e-8:
            history.popleft()
        signal = original_sense(a)
        angle = signal[1]+body.heading if signal is not None else None
        if angle is not None:
            history.append((t,angle))
        if body.energy >= prior.THRESHOLD:
            open_windows.pop(key,None)
            return result
        target = min(food,key=lambda p:(math.dist(p,(body.x,body.y)),p),default=None)
        dist = math.dist(target,(body.x,body.y)) if target is not None else math.inf
        if dist > prior.RADIUS:
            open_windows.pop(key,None)
            return result
        counts["near_decisions"] += 1
        if body.prev_collision:
            trigger = "collision"
        else:
            temp,sensors = parent.SIM.aq.c.thermal_sense(a.w,1.)
            trigger = "thermal" if parent.SIM.aq.c.protect(a.baseline,temp,sensors,"priority")[1] > 0 else "clear"
        counts[trigger] += 1
        w = open_windows.get(key)
        if w is None or t-w["last"] > prior.DECISION_STEP+prior.EPS:
            w = dict(start=t,last=t,checks=[],guards=Counter())
            rows[key].append(w)
            open_windows[key] = w
        w["last"] = t
        w["guards"][trigger] += 1
        if dist <= 1e-8:
            counts["coincident_target"] += 1
            aim = None
        else:
            aim = math.atan2(target[1]-body.y,target[0]-body.x)
        mem = memory_bearing(history)
        e = error(angle,aim) if aim is not None and angle is not None else None
        em = error(mem,aim) if aim is not None and mem is not None else None
        counts["instant_bearings"] += int(e is not None)
        counts["memory_bearings"] += int(em is not None)
        if trigger == "clear":
            counts["clear_directional"] += int(e is not None)
        w["checks"].append((trigger,e,em))
        observed[key] = (trigger,signal)
        return result

    def policy_sensor(a):
        state = original_sense(a)
        key = a.individual.individual_id
        if key in observed:
            trigger, shadow = observed.pop(key)
            assert trigger == "clear" and shadow == state
            counts["actual_calls_near"] += 1
        return state

    # No observer changes the baseline or the data passed to the actual policy.
    # Do not keep blocked observations in the map checked by the policy sensor hook.
    def wrapped(a, food, snapshot, t, mode):
        observed.pop(a.individual.individual_id,None)
        return decide(a,food,snapshot,t,mode)

    with patch.object(base,"decide",wrapped), patch.object(parent,"sensor_state",policy_sensor):
        raw = parent.trial(seed,world,"local",seconds)
    assert sum(counts[g] for g in ("collision","thermal","clear")) == counts["near_decisions"]
    assert counts["actual_calls_near"] == counts["clear"]
    return raw, dict(counts), dict(rows)


def assess(rows, eligible_only):
    # Predeclared unit: within-window mean, then equally weighted windows per seed.
    by_seed = defaultdict(list)
    window_count = 0
    for row in rows:
        for windows in row["windows"].values():
            for win in windows:
                src = [(e,m) for g,e,m in win["checks"] if not eligible_only or g=="clear"]
                independent = [(e,m) for e,m in src if e is not None and m is not None]
                if not independent:
                    continue
                window_count += 1
                by_seed[row["seed"]].append((
                    st.mean(e for e,m in independent),st.mean(m for e,m in independent),
                    st.mean(e<=NEAR_ANGLE for e,m in independent),st.mean(m<=NEAR_ANGLE for e,m in independent)))
    seeds = {s: [st.mean(k) for k in zip(*v)] for s,v in sorted(by_seed.items())}
    result = dict(matched_windows=window_count,matched_seeds=len(seeds),by_seed=seeds)
    if not seeds:
        return result
    e,em,g,gm = [st.mean(k) for k in zip(*seeds.values())]
    result.update(instant_mean_error_deg=e,memory_mean_error_deg=em,instant_within_45=g,memory_within_45=gm)
    if len(seeds) in T95:
        values = [k[0]-k[1] for k in seeds.values()]
        avg = st.mean(values)
        d = T95[len(values)]*st.stdev(values)/math.sqrt(len(values))
        result["memory_error_reduction_ci95_deg"] = [avg-d,avg+d]
    return result


def smoke():
    assert error(math.pi,-math.pi) < 1e-8
    assert error(.0,math.pi/2)==90.
    assert memory_bearing([(0,0),(.2,0)]) is None
    assert abs(abs(memory_bearing([(0,math.pi),(.2,-3.1),(.4,3.1)]))-math.pi)<1e-8
    assert not set(SEEDS)&set(prior.SEEDS) and not set(WORLDS)&set(prior.WORLDS)
    for i,w in enumerate(WORLDS):
        s = 306090+i
        with patch.object(prior,"THRESHOLD",91.):
            a,c,_ = evaluate(s,w,40)
        assert a == parent.trial(s,w,"local",40), "Observer changed policy"
    print("LIFE266 angular wrap, causal frame conversion and matched replay passed",flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("test","run"))
    if p.parse_args().mode == "test":
        return smoke()
    rows,total = [],Counter()
    for s,w in product(SEEDS,WORLDS):
        raw,c,windows = evaluate(s,w,720)
        rows.append(dict(seed=s,world=w,counts=c,windows=windows,alive=raw["alive"],energy=raw["energy"]))
        total.update(c)
    all_shadow = assess(rows,False)
    in_use = assess(rows,True)
    result = dict(episodes=len(rows),seeds=len(SEEDS),totals=dict(total),
                  windows=sum(len(a) for r in rows for a in r["windows"].values()),
                  sampled_windows=sum(any(x[0]=="clear" for x in win["checks"]) for r in rows for a in r["windows"].values() for win in a),
                  all_shadow=all_shadow,actual_policy_eligible=in_use,training=False,promotion=False)
    out = Path("life266-output")
    out.mkdir(exist_ok=True)
    for n,obj in (("summary",result),("worlds",rows)):
        (out/(n+".json")).write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result),flush=True)


if __name__ == "__main__":
    main()
