# LIFE41 — Esito del controllo motorio

Run [48886180626](https://github.com/kkongiu/neuroevolution-lab/actions/runs/48886180626), eseguito l'11 dicembre 2026 (Europe/Rome), commit `09ca39329c2ac962cab6bfc7de9e0d4222450d05`. Archiviato il 12 dicembre (Europe/Rome). Tutti i 18 job completati, 16 semi appaiati per 48 mondi, 240 s simulati.

| Braccio | Correzioni per mondo | Pasti per mondo | Pasti/costo |
|---|---:|---:|---:|
| Pausa nativa | 0 | 118,44 | 0,074115 |
| Segno casuale | 1.392,13 | 120,50 | 0,074944 |
| Segno verso il cibo | 1.058,44 | 120,06 | 0,074720 |

La sterzata informata supera la soglia d'esposizione ma non dimostra un vantaggio. Differenze appaiate di efficienza: +0,000605 contro la pausa (IC95% −0,003882 / +0,005092) e −0,000225 contro il caso (−0,003686 / +0,003237). Pasti contro pausa: +1,625 (−7,49 / +10,74). Tutti e quattro i limiti di costo, sopravvivenza, contatti e urti al muro sono rispettati, ma nessuno dei tre criteri di superiorità; `positive_control=false`.

Non è una prova che l'apprendimento non possa funzionare, né una prova di equivalenza. Le traiettorie divergono e i conteggi di esposizione possono differire. Il conteggio delle correzioni riguarda il comando richiesto, non la sterzata effettiva. Non promuovere alcun controller. Il prossimo passo separa risposta del motore e raggiungibilità della fonte usando lo stesso stato nei tre rami, senza cercare una soglia più favorevole. Archivio ricostruito dalle 48 righe `BAI_LIFE41_ARM` e dall'aggregato `BAI_LIFE41_SUMMARY`; i record individuali completi restano negli artefatti Actions.
