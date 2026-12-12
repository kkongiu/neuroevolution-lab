# LIFE129 — learned delayed association results
2026-12-12 CET. Protocol e644af86, code 3af53578, raw report 93a592dd. All 32 seeds, two tasks, five test delays and six validation arms completed. 262144 training decisions + 983040 frozen test decisions = 1245184 synthetic decisions (not ecological).
| Delay | Persistent | Erased | Memoryless | Decaying trace |
|---|---:|---:|---:|---:|
| 2 | .81366 | .49457 | .49695 | .81366 |
| 8 | .82318 | .50415 | .50104 | .82318 |
| 16 | .81158 | .50031 | .49799 | .49811 |
| 32 | .81598 | .50287 | .50140 | .49719 |
| 64 | .82080 | .50311 | .50659 | .50208 |
All four preregistered gates passed. Pooled unseen 32/64 delay paired reward differences: persistent-erased +.315399 CI [.309292,.321507]; persistent-memoryless +.314392 [.308155,.320475]; persistent-shifted +.461395 [.404316,.518475]. Negative persistent-erased -.003723 [-.009155,.001709], inside equivalence bounds +/- .03. Learned arbitrary balanced mapping from chosen reward only; no mapping supplied. All learned estimates frozen during test. A persistent register, write/read schedule and cue encoding are explicitly engineered; this is a stand-alone learned associative memory benchmark, not yet integrated with LIFE128 nor delayed credit through multiple actions. No merge. The trace threshold at 16 ticks is subject to floating-point rounding; its long-delay failure is expected and it is secondary. Mapping varies by seed, training and test use separate episode streams, not unseen mappings at test.
