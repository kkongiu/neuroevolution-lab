"""LIFE263 exploratory local-sensor student; simulated ecology only."""
import argparse
from collections import Counter, defaultdict
import itertools
import json
import math
from pathlib import Path
import statistics
from unittest.mock import patch

from neuroevolution import bai_life259_coarse_access as prior

STEP = math.tau / 8
TRAIN = range(303100, 303106)
HOLDOUT = range(303200, 303212)
TRAIN_WORLDS = (56201, 56213)
HOLDOUT_WORLDS = (56239, 56263)
SIM = prior.sim
FIELDS = SIM.enc.fields


def sensor_state(a):
    _, od = FIELDS.odor(a.w, a.eye)
    total = sum(od)
    x = sum(v * math.cos(h) for v, h in zip(od, a.eye.centers))
    y = sum(v * math.sin(h) for v, h in zip(od, a.eye.centers))
    strength = math.hypot(x, y)
    if total <= 1e-9 or strength <= 1e-9:
        return None
    key = (math.floor(2 * math.log2(total)), min(7, int(8 * strength / total)),
           min(4, max(0, int(a.w.body.energy / 20))))
    return key, math.atan2(y, x)


def safe(a):
    if a.w.body.prev_collision:
        return False
    temp, sensors = SIM.aq.c.thermal_sense(a.w, 1.)
    return SIM.aq.c.protect(a.baseline, temp, sensors, 'priority')[1] <= 0.


def teacher(a, food, bearing):
    b = a.w.body
    target = prior.nearest(food, b.x, b.y)
    if target is None or math.dist(target, (b.x, b.y)) > prior.RADIUS:
        return -1
    angle = math.atan2(target[1] - b.y, target[0] - b.x) - b.heading
    return math.floor((angle - bearing) / STEP + .5) % 8


def fitted(bins):
    model = {}
    for key, counts in sorted(bins.items()):
        total = sum(counts.values())
        if total < 12 or counts[-1] / total > .25:
            continue
        label = max(range(8), key=lambda k: (counts[k], -k))
        if counts[label] / total >= .55:
            model[key] = label
    return model


def trial(seed, world, arm, seconds, model=None, bins=None):
    if arm == 'coarse':
        return prior.trial(seed, world, 3, 'coarse', seconds)
    pulses, founders, offers = [], [], Counter()
    plan0 = FIELDS.plan

    def plan(*a, **kw):
        p = tuple(plan0(*a, **kw))
        pulses.extend(p)
        return p

    def watch(phase, t, live, species, transfers):
        if phase == 'start' and t == 0:
            founders.extend((a.individual.individual_id, a.individual.genome.fingerprint,
                             a.w.body.x, a.w.body.y, a.w.body.heading, a.w.body.energy) for a in live)
        return ()

    class Adapter(prior.BASE_AGENT):
        def decide(self, food, snapshot, t, mode):
            super().decide(food, snapshot, t, mode)
            if not safe(self):
                return
            state = sensor_state(self)
            if state is None:
                return
            key, bearing = state
            if arm == 'train':
                bins[key][teacher(self, food, bearing)] += 1
            if arm == 'student':
                label = model.get(key)
                if label is not None:
                    bearing += label * STEP
                    offers[self.individual.individual_id] += 1
            self.baseline = prior.steering(bearing)

    with patch.object(FIELDS, 'plan', plan), patch.object(SIM.m, 'choices', return_value=()), \
         patch.object(SIM, 'Agent', Adapter):
        r = SIM.episode(seed, world, prior.INTERVAL, 'off', horizon=seconds, physical_seconds=True,
                        predators=0, prey_count=2, rare=False, food_multiplier=3,
                        food_layout='clustered', hunt_observer=watch)
    assert len(founders) == len(r['records']) == 2 and not r['births'] and not r['attacks']
    assert not r['energy_topup'] and 0 <= r['meals'] <= r['supplied'] <= r['scheduled_food_units']
    for p in r['records']:
        assert abs(90 - p['cost'] + p['gain'] - p['energy']) <= prior.TOL
    return dict(founders=founders, pulses=pulses, offers=dict(offers), **{k:r[k] for k in (
        'seconds', 'records', 'alive', 'contacts', 'meals', 'gain', 'cost', 'energy',
        'scheduled_food_units')})


def group(seed, world, seconds, model):
    # The student and local baseline must run even when teacher geometry is forbidden.
    with patch.object(prior, 'nearest', side_effect=AssertionError('oracle accessed in holdout')):
        a = trial(seed, world, 'local', seconds)
        b = trial(seed, world, 'student', seconds, model)
    c = trial(seed, world, 'coarse', seconds)
    for k in ('founders', 'pulses', 'scheduled_food_units'):
        assert a[k] == b[k] == c[k], k
    for r in (a, b, c):
        r.pop('trace', None)
    return dict(local=a, student=b, coarse=c)


def smoke():
    assert not set(TRAIN) & set(HOLDOUT) and not set(TRAIN_WORLDS) & set(HOLDOUT_WORLDS)
    bins = defaultdict(Counter)
    train = trial(303090, TRAIN_WORLDS[0], 'train', 40, bins=bins)
    a = group(303090, TRAIN_WORLDS[0], 40, model={})
    assert a['student'] == a['local']
    assert train['records'] == a['local']['records']
    old = prior.trial(303090, TRAIN_WORLDS[0], 3, 'local', 40)
    assert all(a['local'][k] == old[k] for k in a['local'])
    assert bins and fitted({(1,2,3): Counter({1:10,-1:2})}) == {(1,2,3): 1}
    print('LIFE263 lineage, no-oracle and matched-world smoke passed', flush=True)


METRICS = ('meals', 'gain', 'cost', 'energy', 'alive', 'contacts')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('test','run'))
    args = p.parse_args()
    if args.mode == 'test':
        return smoke()
    bins = defaultdict(Counter)
    for s,w in itertools.product(TRAIN, TRAIN_WORLDS):
        trial(s,w,'train',360,bins=bins)
    model = fitted(bins)
    print(f'Frozen training bins: {len(model)}/{len(bins)}', flush=True)
    rows = []
    for s,w in itertools.product(HOLDOUT,HOLDOUT_WORLDS):
        rows.append(dict(seed=s,world=w,arms=group(s,w,720,model)))
    comparisons = {}
    for arm,ref in (('student','local'),('coarse','local'),('student','coarse')):
        comparisons[f'{arm}/{ref}'] = {
            k: prior.ci([statistics.mean(r['arms'][arm][k]-r['arms'][ref][k]
                         for r in rows if r['seed']==s) for s in HOLDOUT]) for k in METRICS}
    cells = {arm:{'mean_net':statistics.mean(r['arms'][arm]['energy']-180 for r in rows),
                  'both_alive':sum(r['arms'][arm]['alive']==2 for r in rows),
                  'corrections':sum(sum(r['arms'][arm]['offers'].values()) for r in rows)}
             for arm in ('local','student','coarse')}
    summary = dict(training_episodes=len(TRAIN)*len(TRAIN_WORLDS), groups=len(rows),
                   holdout_episodes=len(rows)*3, learned_bins=len(model),
                   cells=cells, effects=comparisons, promotion=False)
    out = Path('life263-output')
    out.mkdir(exist_ok=True)
    for name,obj in [('summary',summary),('worlds',rows),('frozen-student',sorted(model.items()))]:
        (out/f'{name}.json').write_text(json.dumps(obj,allow_nan=False,indent=2)+'\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
