"""R31C: independent episodes, serialized replay and genotype reintroduction."""
import argparse
import json
from pathlib import Path
from neuroevolution import flyloop_r31a as ledger, flyloop_r31b as validator
from neuroevolution import flyloop_r30b as base

def run(out):
    life = base.life
    dna = life.enc.dna
    count = births = variants = restored_trials = 0
    loci = set()
    with Path(out).open('x', encoding='utf-8') as f:
        for seed in base.SEEDS:
            for env in base.CONTEXTS:
                for interval in base.INTERVALS:
                    for arm, rep in [('off', 0), ('rare', 0), ('rare', 1)]:
                        result, data = ledger.episode(seed, env, interval, arm, rep)
                        assert result == base.trial(seed, env, interval, arm, rep)
                        line = json.dumps(data, allow_nan=False)
                        decoded = json.loads(line)
                        restored = validator.replay(decoded)
                        count += len(restored)
                        births += len(data['births'])
                        variants += len(data['variants'])
                        loci.update(v['locus'] for v in data['variants'].values())
                        # Reintroduce a historical descendant as a new founder.
                        # Compare reconstructed and archived genotypes in identical fresh worlds.
                        if data['births']:
                            k = data['births'][0]['child']
                            def genotype(payload):
                                g = dna.Genome.decode(json.dumps(dict(schema=2, **payload['genome'])))
                                return g, life.m.ReproductiveGenes(**payload['reproductive_genes'])
                            a = genotype(restored[k])
                            b = genotype(decoded['genomes'][decoded['individuals'][k]])
                            assert a == b
                            assert life.episode(seed, env, interval, 'pheromone', horizon=120,
                                                founder_override=a) == life.episode(
                                                seed, env, interval, 'pheromone', horizon=120,
                                                founder_override=b)
                            restored_trials += 1
                        f.write(line + '\n')
                        f.flush()
                print('progress', seed, env, interval, count, births, variants, flush=True)
    summary = dict(individuals=count, births=births, variants=variants,
                   distinct_loci=sorted(loci), reintroductions=restored_trials,
                   episodes=len(base.SEEDS)*len(base.CONTEXTS)*len(base.INTERVALS)*3)
    print(json.dumps(summary), flush=True)
    return summary

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    run(p.parse_args().out)
