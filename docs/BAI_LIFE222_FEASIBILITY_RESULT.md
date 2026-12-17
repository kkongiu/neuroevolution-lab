# LIFE222: feasibility at the native energy budget (2026-12-17)

[Preregistered design](BAI_LIFE222_FEASIBILITY_PROTOCOL.md), 216 episodes, 12 fresh seeds, two layouts, three food schedules and three strategies. [Actions run](https://github.com/kkongiu/neuroevolution-lab/actions/runs/50038647086). Original ZIP and summary preserved: concatenate the ordered parts and check the [manifest](../reports/life222-feasibility/manifest.json). Archive independently verified: exact grid, matched founders/schedules, energy conservation and 18 aggregate cells. The campaign mislabeled full-horizon episodes because the metric checked 239.9 instead of the native 240-second endpoint: the raw ledgers timestamped 210 horizon episodes at 240 and none at 239.9. Only endpoint classification is corrected, not initial energy, survival, schedule, costs or threshold; code fix 99ea7463b4516a2a3fb441cb38cfd5ac7eeb8e87. [Recomputed counts](../reports/life222-feasibility/corrected-endpoint-counts.json) from original ledgers without rerunning. The raw summary's zero balance is not the scientific result.

| Layout / units per pulse | Native: balanced; mean net | Local: balanced; mean net | Nearest food: balanced; mean net |
|---|---:|---:|---:|
| 49157/1 | 0/12; -142.84 | 0/12; -148.35 | 0/12; -141.18 |
| 49157/5 | 5/12; -12.07 | 7/12; -11.73 | 3/12; -16.92 |
| 49157/12 | 1/12; -24.16 | 5/12; -28.81 | 5/12; -41.39 |
| 49271/1 | 0/12; -144.43 | 0/12; -138.64 | 0/12; -145.38 |
| 49271/5 | 0/12; -39.52 | 5/12; -3.90 | 3/12; -6.19 |
| 49271/12 | 1/12; -48.90 | 5/12; -47.65 | 8/12; -17.81 |

48/216 episodes satisfy both founders alive and each retaining at least initial energy: native 7, local 22, nearest-food witness 19. This shows feasibility in some realized medium/high-dose settings, not reliable balance (mean net remains negative in every cell). At one unit per pulse, maximum intake 144 vs unavoidable full-duration cost 288 rules out joint energy neutrality in all 24 distinct seed/layout worlds across the three policies. A failed witness at higher doses does not establish impossibility. No promoted strategy, no claim of superiority from descriptive counts. More scheduled food does not guarantee better performance; most 12-unit arms also had more contact ticks, an association not a causal explanation, and earlier loss of a founder lowers total costs.

**LIFE223 direction:** use fresh paired seeds and passive replay telemetry to distinguish costs during peer/wall contact from unrewarded search or feeding opportunities, with explicit event and active-time denominators; require unchanged trajectories for instrumentation. Prioritize native versus local at 5 and 12 units, then decide if a separate causal intervention is justified. No LIFE223 execution in this checkpoint.
