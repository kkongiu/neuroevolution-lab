# LIFE196: two-horizon lookahead (2026-12-15)

Source dcb9ab00579fc0b5dcb4fef58fb24dd7edab7356, run 49647727339. Original ZIP, digest and unmodified summary under reports/life196. 960 unique rows, byte-exact replay of both JSON files; 25 paired intervals independently reproduced. All arms survived.

**6/10, not promoted.** Dynamic used both horizons, and passed stable and null margins. Right after reversal it did not beat fixed 36 (−0.00187 [−0.01782, 0.01407]) and did not retain the benefit of the fast gate that can stop planning (−0.13118 [−0.15483, −0.10754] energy per scheduled window tick). Against mixed horizons across heterogeneous regimes +0.01275 [−0.00085, 0.02634], inconclusive. The heterogeneous average search-node reduction was 8.86%, short of the preregistered 10%; node counts are not measured runtime or agent energy. No score threshold changes.

Use the frozen slow and fast selective gates, rather than the rejected dynamic horizon, for LIFE197 geometry transfer.
