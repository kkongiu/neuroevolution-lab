# LIFE45 — Esito, 12 dicembre 2026

[Workflow riuscito](https://github.com/kkongiu/neuroevolution-lab/actions/runs/48917415519), commit `7b81132ca5fa781c2639b1884ae039a7b5d8c2c4`. Otto semi nuovi, tre bracci (24 mondi), 240 s simulati. Calendario alimentare e fondatori appaiati. I test di parità nativa e il collaudo con esposizione sono passati; seed smoke escluso. [Dati per mondo e aggregati](../reports/BAI_LIFE45_summary.json); [ZIP originale con dettaglio per individuo e smoke](../reports/BAI_LIFE45_search.zip).

| Esito | Pausa nativa | Bussola ruotata | Bussola verso il cibo |
|---|---:|---:|---:|
| Pasti totali | 1.053 | 1.055 | 983 |
| Sopravvissuti totali (inizialmente 96) | 75 | 76 | 71 |
| Passi con correzione non soppressa da pausa/contatto/muro | 0 | 8.353 | 8.005 |

Esposizione richiesta superata in 8/8 semi; effetto medio appaiato sull'efficienza alimentare della bussola informata **−3,72% rispetto al nativo e −3,65% rispetto al ruotato**, contro il +5% richiesto. Vince rispetto a entrambi in 3/8 semi (minimo 6); cinque violazioni di sopravvivenza contro il nativo, cinque del margine sui contatti, una del margine sul muro, nessuna sul costo. Nessun vantaggio sostenuto per questa politica e nessuna promozione. Una parte del doppio confronto è correlata; i passi non sono repliche indipendenti. Il segnale privilegiato non è memoria e questo test non esclude altre strategie di ricerca o accesso al cibo.

Decisione: non calibrare a posteriori il puntamento sulla fonte. Cambiare l'informazione usata: esplorazione senza bersaglio, guidata dal tempo trascorso dall'ultima visita.
