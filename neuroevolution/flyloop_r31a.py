"""Passive R31A ledger; no new hashes or random draws."""
import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from neuroevolution import flyloop_r30b as base

def episode(seed, env, interval, arm, rep, horizon=base.HORIZON, live_limit=None):
    life = base.life
    enc = life.enc
    genomes = []
    individuals = {}
    events = []

    def register(key, genome, genes):
        payload = dict(genome=asdict(genome), reproductive_genes=asdict(genes))
        if payload not in genomes:
            genomes.append(payload)
        assert key not in individuals
        individuals[key] = genomes.index(payload)

    for i in range(2):
        genome = replace(enc.dna.founder(seed, 'turn', True),
                         satiety_enabled=True, satiety_threshold=50.,
                         satiety_sensitivity=.06)
        if i:
            genome = replace(genome, brake='constant')
        register(f'A-{i}', genome, life.m.ReproductiveGenes())

    def hook(a, b, child, event):
        if arm == 'rare':
            child, event = base.transform(a, b, child, event, salt=rep)
        for parent in (a, b):
            saved = genomes[individuals[parent.id]]
            assert saved == dict(genome=asdict(parent.individual.genome),
                                 reproductive_genes=asdict(parent.genes))
        register(child.id, child.individual.genome, child.genes)
        events.append(child.id)
        return child, event

    if arm not in base.ARMS:
        raise ValueError(arm)
    result = life.episode(seed, env, interval, 'pheromone', horizon=horizon,
                          limit=base.LIMIT, birth_transform=hook, live_limit=live_limit)
    result.update(arm=arm, rep=rep, **base.pedigree(result))
    assert events == [b['child'] for b in result['births']]
    assert set(individuals) == {r['id'] for r in result['records']}
    ledger = dict(schema=1, context=dict(seed=seed, env=env, interval=interval,
                  arm=arm, rep=rep, horizon=horizon, live_limit=live_limit), genomes=genomes,
                  individuals=individuals, births=result['births'],
                  deaths=result['deaths'], records=result['records'],
                  variants=result['variants'], carrier_tags=result['carrier_tags'])
    return result, ledger

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--horizon', type=int, default=base.HORIZON)
    args = p.parse_args()
    with Path(args.out).open('x', encoding='utf-8') as f:
        for arm in base.ARMS:
            result, ledger = episode(35100, 48200, 2, arm, 1, args.horizon)
            assert result == base.trial(35100, 48200, 2, arm, 1, args.horizon)
            f.write(json.dumps(ledger, allow_nan=False) + '\n')
            f.flush()
            print(arm, len(ledger['individuals']), len(ledger['genomes']))

if __name__ == '__main__':
    main()
