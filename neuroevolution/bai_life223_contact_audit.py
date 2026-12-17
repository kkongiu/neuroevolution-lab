"""LIFE223: read-only per-founder movement and contact instrumentation."""
import argparse
from collections import Counter
import gzip
import itertools
import json
import math
from pathlib import Path
import platform
from unittest.mock import patch

from neuroevolution import bai_life222_feasibility as base

sim = base.sim
SEEDS = range(263000, 263012)
WORLDS = base.WORLDS
DOSES = (5, 12)
ARMS = ('native', 'local')
TOL = 1e-6


def observe(key, seconds=240):
    seed, world, dose, arm = key
    raw, pending, prev = [], {}, {}
    move0, separate0, feed0 = base.BASE_AGENT.move_at, sim.separate, sim.feed

    def move(agent, t, **kw):
        ident = agent.individual.individual_id
        body = agent.w.body
        old, energy = (body.x, body.y), body.energy
        result = move0(agent, t, **kw)
        assert ident not in pending
        pending[ident] = [round(t/sim.DT), ident, result['metabolic_cost'],
                          result['moved'], bool(result['collision']), old]
        assert abs(energy-body.energy-result['metabolic_cost']) < TOL
        return result

    def separate(agents, old, collision_pairs=None):
        hits = separate0(agents, old, collision_pairs)
        for agent in agents:
            ident = agent.individual.individual_id
            row = pending[ident]
            xy = (agent.w.body.x, agent.w.body.y)
            assert row.pop() == tuple(old[ident])
            wall, peer = row[4], ident in hits
            prior = prev.get(ident, (-2, False, False))
            adjacent = prior[0] == row[0]-1
            prev[ident] = (row[0], wall, peer)
            row.extend([peer, math.dist(xy, old[ident]),
                        wall and not (adjacent and prior[1]),
                        peer and not (adjacent and prior[2])])
        return hits

    def feed(agents, food, t):
        before = {a.individual.individual_id: (a.gain, a.meals) for a in agents}
        available = len(food)
        result = feed0(agents, food, t)
        for agent in agents:
            ident = agent.individual.individual_id
            gain0, meals0 = before[ident]
            row = pending.pop(ident)
            raw.append(row + [available, agent.gain-gain0, agent.meals-meals0])
        assert not pending
        return result

    with patch.object(base.BASE_AGENT, 'move_at', move), patch.object(sim, 'separate', separate), patch.object(sim, 'feed', feed):
        observed = base.trial(*key, seconds=seconds)
    assert observed == base.trial(*key, seconds=seconds)
    assert len({tuple(row[:2]) for row in raw}) == len(raw)
    for p in observed['records']:
        assert any(row[1] == p['id'] for row in raw), p
        mine = [r for r in raw if r[1] == p['id']]
        assert abs(sum(r[2] for r in mine)-p['cost']) < TOL
        assert abs(sum(r[10] for r in mine)-p['gain']) < TOL
        assert sum(r[11] for r in mine) == p['meals']
    assert sum(r[5] for r in raw) == observed['contacts']
    assert all(len(r) == 12 and all(math.isfinite(x) and x >= 0 for x in (r[2],r[3],r[6],r[10])) and r[11] in (0,1) for r in raw)
    return observed, raw


def totals(rows):
    by = {}
    for _, _, debit, path, wall, peer, realized, wall_on, peer_on, count, gain, meal in rows:
        kind = ('both' if wall and peer else 'wall' if wall else 'peer' if peer
                else 'meal' if meal else 'no_meal_food_present' if count else 'no_meal_food_absent')
        c = by.setdefault(kind, Counter())
        c.update(ticks=1, debit=debit, gain=gain, path=path, realized=realized,
                 wall_onsets=wall_on, peer_onsets=peer_on, meals=meal,
                 rollback_path=max(0.,path-realized) if peer else 0.)
    return by


def describe_cells(runs):
    cells, qualifying = {}, {}
    for world, dose, arm in itertools.product(WORLDS, DOSES, ARMS):
        acc = {}
        for run in runs:
            if tuple(run['key'][1:]) != (world, dose, arm):
                continue
            for kind, counts in run['categories'].items():
                acc.setdefault(kind, Counter()).update(counts)
        debit = sum(x['debit'] for x in acc.values())
        path = sum(x['path'] for x in acc.values())
        seconds = sim.DT * sum(x['ticks'] for x in acc.values())
        both = acc.get('both', Counter())
        shares = {flag: (acc.get(flag, Counter())['debit']+both['debit'])/debit if debit else None
                  for flag in ('wall','peer')}
        shares['rollback'] = sum(x['rollback_path'] for x in acc.values())/path if path else None
        for flag, fraction in shares.items():
            label = f'{arm}/{flag}'
            qualifying[label] = qualifying.get(label,0) + (fraction is not None and fraction >= .10)
        cells[f'{world}/{dose}/{arm}'] = dict(founder_active_seconds=seconds,
            shares=shares, rates_per_founder_second={k:{m:v/seconds for m,v in c.items()}
                                                     for k,c in acc.items()})
    return dict(cells=cells, qualifying_cells=qualifying,
                contact_followon=any(n>=3 for n in qualifying.values()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('test','run'))
    parser.add_argument('out', nargs='?', default='life223-output')
    args = parser.parse_args()
    if args.mode == 'test':
        sample = [(0,'one',1.,2.,False,True,0.,False,True,1,0.,0),
                  (1,'one',1.,2.,False,False,2.,False,False,0,0.,0)]
        a = totals(sample)
        assert a['peer']['rollback_path']==2 and a['no_meal_food_absent']['ticks']==1
        for arm in ARMS:
            observed, raw = observe((263987,WORLDS[0],5,arm), 24)
            assert len(raw) and sum(x['ticks'] for x in totals(raw).values()) == len(raw)
        print('LIFE223 fixtures passed')
        return
    out = Path(args.out)
    out.mkdir(parents=True,exist_ok=True)
    by, runs = {}, []
    fields = ['tick','founder','debit','path','wall','peer','realized','wall_onset',
              'peer_onset','food_count_before_feed','gain','meal']
    with gzip.open(out/'ticks.jsonl.gz','wt') as f:
        for key in itertools.product(SEEDS,WORLDS,DOSES,ARMS):
            seed,world,dose,arm = key
            observed,raw = observe(key)
            matched = (world,dose,seed)
            if matched in by:
                assert by[matched] == (observed['founders'],observed['pulses'])
            else:
                by[matched] = (observed['founders'],observed['pulses'])
            f.write(json.dumps(dict(key=key, fields=fields, rows=raw),allow_nan=False,separators=(',',':'))+'\n')
            runs.append(dict(key=key, categories=totals(raw),ledger=observed))
    assert len(runs)==96 and len(by)==48
    (out/'summary.json').write_text(json.dumps(dict(stage=223,episodes=len(runs),matched_pairs=len(by),
        python=platform.python_version(),dt=sim.DT,checks='all pass',promotion=False,**describe_cells(runs),runs=runs),allow_nan=False))


if __name__ == '__main__':
    main()
