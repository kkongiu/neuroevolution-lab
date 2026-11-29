"""Independent replay of serialized R31A records, without simulator RNG."""
import argparse
import copy
import json
from pathlib import Path

def replay(ledger):
    bank = ledger['genomes']
    index = ledger['individuals']
    records = {r['id']: r for r in ledger['records']}
    assert len(records) == len(ledger['records'])
    restored = {k: copy.deepcopy(bank[index[k]]) for k in ('A-0', 'A-1')}
    tags = {k: {} for k in restored}
    variants = {}
    for birth in ledger['births']:
        e = birth['event']
        k = birth['child']
        a, b = e['parents']
        assert k not in restored and k == e['child']
        assert set(birth['parents']) == {a, b}
        assert records[k]['generation'] == 1 + max(records[a]['generation'], records[b]['generation'])
        p = [restored[a], restored[b]]
        d = e['donors']
        assert d['mode'] == 'whole' and len(d['neural_blocks']) == 1
        donors = dict(d['loci'], neural=d['neural_blocks'][0])
        assert set(donors) == set(p[0]['genome'])
        assert all(v in (0, 1) for v in donors.values())
        rd = e['reproductive_donors']
        assert set(rd) == set(p[0]['reproductive_genes'])
        assert all(v in (0, 1) for v in rd.values())
        child = dict(genome={l: copy.deepcopy(p[v]['genome'][l]) for l,v in donors.items()},
                     reproductive_genes={l: p[v]['reproductive_genes'][l] for l,v in rd.items()})
        inherited = {}
        for locus in set(tags[a]) | set(tags[b]):
            donor = (donors['neural'] if locus.startswith('neural:') else
                     rd[locus[6:]] if locus.startswith('repro:') else donors[locus])
            source = (a,b)[donor]
            if locus in tags[source]:
                inherited[locus] = tags[source][locus]
        changes = e['mutations'] + e.get('reproductive_mutations', [])
        for change in changes:
            locus = change['locus']
            if locus.startswith('neural:'):
                target, key = child['genome']['neural'], int(locus[7:])
                assert 0 <= key < len(target)
            elif locus.startswith('repro:'):
                target, key = child['reproductive_genes'], locus[6:]
            else:
                target, key = child['genome'], locus
            assert target[key] == change['before'] != change['after']
            target[key] = change['after']
        if changes:
            assert len(changes) == 1
            v = e['rare_mutation']
            assert all(v[k0] == changes[0][k0] for k0 in ('locus','before','after'))
            vid = v['variant_id']
            assert vid not in variants
            variants[vid] = k
            inherited[v['locus']] = vid
        else:
            assert 'rare_mutation' not in e
        restored[k] = child
        tags[k] = inherited
    assert set(restored) == set(index) == set(records)
    for k, genome in restored.items():
        assert genome == bank[index[k]], k
    assert tags == ledger['carrier_tags']
    assert set(variants) == set(ledger['variants'])
    for vid, origin in variants.items():
        v = ledger['variants'][vid]
        carriers = {k for k,t in tags.items() if vid in t.values()}
        assert v['origin'] == origin
        assert carriers == set(v['carrier_ids'])
        assert len(carriers) == v['carriers']
        assert sum(records[k]['alive'] for k in carriers) == v['final_carriers']
    return restored

def main():
    p = argparse.ArgumentParser()
    p.add_argument('ledger')
    args = p.parse_args()
    for line in Path(args.ledger).read_text().splitlines():
        ledger = json.loads(line)
        restored = replay(ledger)
        print(ledger['context'], 'reconstructed', len(restored), 'variants', len(ledger['variants']))
        if ledger['births']:
            bad = copy.deepcopy(ledger)
            bad['births'][0]['event']['donors']['neural_blocks'][0] = 2
            try:
                replay(bad)
            except AssertionError:
                pass
            else:
                raise AssertionError('invalid donor accepted')

if __name__ == '__main__':
    main()
