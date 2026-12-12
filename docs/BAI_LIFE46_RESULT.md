# LIFE46 — Esito, 12 dicembre 2026

[Workflow riuscito](https://github.com/kkongiu/neuroevolution-lab/actions/runs/48923359796), commit `e9ee6fd409d1334c1ef769da99f7ef776af0bea1`. Otto semi nuovi, tre bracci (24 mondi), 240 s simulati; parità con il controllo nativo verificata. Smoke escluso. [Righe per mondo e aggregati](../reports/BAI_LIFE46_summary.json); [ZIP originale](../reports/BAI_LIFE46_novelty.zip), con dettaglio per individuo.

| Diagnostica | Pausa nativa | Segno casuale | Memoria visite |
|---|---:|---:|---:|
| Decisioni in stato di ricerca senza cibo vicino | 7.045 | 7.315 | 7.587 |
| Bloccate dal controllo statico del muro | 13 | 13 | 0 |
| Bloccate dalla proiezione senza cella | 0 | 0 | 0 |
| Senza contrasto di recenza sufficiente | 6.889 | 7.159 | 7.473 |
| Con contrasto sufficiente | 143 | 143 | 114 |
| Micro-passi con correzione non soppressa | 0 | 460 | 372 |

La memoria delle visite non ha raggiunto l'esposizione prescritta: **3/8 semi su 6/8 richiesti**. Nel braccio memoria 98,5% delle decisioni in ricerca non aveva un contrasto di recenza sufficiente; non era un blocco del muro. Nei soli tre semi esposti, i confronti esplorativi sono −5,40% pasti/costo vs nativo e −4,60% vs casuale, con una violazione nel margine di contatti. Sono risultati parziali, non un test conclusivo dell'efficacia; nessuna promozione. In tutto: pasti 881/886/880 e sopravvissuti 59/61/61 rispettivamente, senza usare i totali per aggirare il gate.

Decisione: non ritoccare il guadagno della sterzata. Separare le cause della mancanza di contrasto: entrambe le direzioni senza traccia, entrambe con recenza simile, o traccia presente fuori dalle due direzioni previste. Confrontare tutto sugli stessi stati nativi prima di cambiare il controllo.
