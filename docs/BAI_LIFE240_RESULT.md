# LIFE240 — Measured local motion improves passive odometry

[Run 50237503254](https://github.com/kkongiu/neuroevolution-lab/actions/runs/50237503254), job 154941895771, green 18 December 2026 at `397a561c522d9334ace6b9fd11ca7b9ccb1f3071`. Artifact 17200517950, SHA-256 `c1fb0cac72932c98a3f4a637ed5aaecaccccdc367f9bc890641a1b3dbee49206`. Independent audit reconstructs vectors and 4,608 errors from exported rates and target vectors, not hidden trajectories. There are 96 episodes and 768 complete windows per horizon, with 12 paired seed means.

| Window | Speed only | Quantized speed + yaw | Improvement [95% CI] | Quantized p90 |
| --- | ---: | ---: | ---: | ---: |
| 4 s | 0.06734 | 0.01672 | 0.05062 [0.03217, 0.06906] | 0.04541 |
| 12 s | 0.44551 | 0.07281 | 0.37270 [0.25927, 0.48612] | 0.20433 |

Passes both relative error gates (~75% and ~84%) and the 12 s p90 ceiling of 0.30 simulated units. Raw-rate means 0.00679 and 0.01880 are descriptive. No absolute heading or location is used in prediction. Local body rates are ideal observations from the simulator, then quantized; the result does not establish robustness to systematic bias, longer windows, policy gains or deployment feasibility.

## LIFE236–240 takeaway

Recent returns to the same grid cells were rare (LIFE236); neither steering history nor planned/applied commands produced a sufficient diagnostic gain (237–239). The informative quantity here is the realized motion rather than the command issued. That is a useful candidate measurement for later controls, not evidence that avoiding revisits saves energy. Native and local strategies are unchanged. No promotion.
