# LIFE171 — trasferimento di esperienza: 4/6, non promosso

14 dicembre 2026, controllo delle 22:28 Europe/Rome. [Workflow 49383964711](https://github.com/kkongiu/neuroevolution-lab/actions/runs/49383964711), job 151989869235 e Validation 49383964465 riusciti. Sorgente `f1a4b419b3944c527e7471178ac362cb10733933`; artefatto GitHub 16804008654, 65.576 byte, SHA-256 `bb043b1227008a13153b0922e7cd670367b237998af20618de511d44bdcf5fba`. ZIP originale, registri per mondo al suo interno, e aggregato in reports/life171-validation. Rigiocati test CLI e campagne con i sorgenti esatti: riepilogo e registro per mondo coincidono byte per byte.

64 semi nuovi 194000–194063, due domini di destinazione, 128 mondi e 32.768 offerte di destinazione. Le 32.768 offerte di origine riportate sono contate sui 128 mondi; ci sono 64 nastri di base di 256 offerte, riusati per la coppia high/low e valutati in profili donatori fast/slow appaiati. I due destinatari condividono opportunità e feedback tra i bracci; non è esplorazione autonoma.

- Dominio più rapido, 64 decisioni iniziali: esperto fast contro partire da zero −0,544 unità/offerta, IC95 [−1,157;+0,068]. Il criterio di vantaggio precoce non passa.
- Dominio più lento: trasferire dal mondo fast peggiora l'inizio di −1,072 [−1,620;−0,524]; partire con l'esperienza slow dà +0,623 [0,212;1,033], confronto diagnostico, non conferma primaria. Nella finestra finale fast e cold coincidono aggregatamente, non dimostra equivalenza generale.
- Il riferimento che conosce la probabilità non batte l'attesa nei primi 64 turni del dominio rapido (−0,029 [−0,913;+0,854]); nel dominio lento sceglie sempre di aspettare. Non sostituire l'oracolo con quello a posteriori per far passare il criterio.
- Passano non inferiorità vs donatore diretto, non inferiorità complessiva e recupero nel dominio lento, e contabilità. Nessun vantaggio generalizzato, nessuna conclusione per l'ecologia continua.

## Controllo analitico del disegno, non nuova prova confermativa

Enumerati i 90 incroci tra i tre ritardi, tre posizioni, due costi e cinque prezzi, pesati secondo i byte hash modulo 3/5 e il bit del costo, assumendo stream uniformi e indipendenti. Dato il modello esatto della prova, il guadagno atteso dell'investimento è la differenza di rendimento senza raccolto, meno il prezzo, più 260 volte la probabilità di maturazione rapida. In high solo 3/90 celle hanno vantaggio positivo, tutte dalla posizione 1, con costo 30 e prezzo 20, per +9 ciascuna: circa 3,37% delle offerte e +0,3035 unità/offerta attese contro l'attesa. In low 0/90. Questo spiega il poco margine del test, non un'impossibilità generale di trasferire conoscenza.

Non ripetere una prova quasi sempre risolta dall'attesa. Prima di scegliere i nuovi semi e osservare esiti, progettare un banco con controllo positivo analitico sufficiente, costi e prezzi sia sopra sia sotto la soglia d'investimento, e una condizione nulla. Tenere separati trasferimento della previsione a parità di leva decisionale e guadagno effettivo; confrontare un priore convenzionale spostato e un priore neutro appaiati, senza selezionare il donatore usando gli esiti di destinazione. F65 e main invariati.
