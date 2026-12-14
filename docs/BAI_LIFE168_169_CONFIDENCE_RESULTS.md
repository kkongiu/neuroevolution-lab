# BioMatter — LIFE168 e LIFE169: esito verificato

Controllo del 14 dicembre 2026, slot 21:28 Europe/Rome. Simulazioni al computer, nessun controllo di animali reali. Confronti per seme appaiato. Per ciascuna campagna: 64 semi indipendenti, quattro regimi, 256 mondi, 131.072 offerte e osservazioni condivise. La scelta dei metodi non determina quale esito osservano: non è un agente autonomo nell'ecologia continua.

## LIFE168 — guardia basata sull'incertezza: 4/6, non promossa

Sorgente `f3821e2fc4bfaf89cb43a0bf57f58a8c4a983a7b`, semi 189000–189063. [Workflow 49368598089](https://github.com/kkongiu/neuroevolution-lab/actions/runs/49368598089), job 151934947400. Nel rallentamento la guardia migliora rispetto al modello non protetto (+2,736 unità/offerta, IC95 [1,773;3,698]), ma non supera la non inferiorità rispetto all'attesa sicura (−0,593, limite inferiore −1,000206, margine preregistrato −1). Nell'accelerazione perde rispetto al modello (−2,212 [−3,331;−1,094]). Non arrotondare la soglia per cambiare l'esito.

## LIFE169 — fiducia adattiva: 4/7, non promossa

Sorgente `7cfcc4282375774dfd1dd49bd7229594df43b688`, semi 191000–191063. [Workflow 49370163143](https://github.com/kkongiu/neuroevolution-lab/actions/runs/49370163143), job 151940517118. Nell'accelerazione recupera +0,939 unità/offerta rispetto alla guardia fissa [0,181;1,697], ma non raggiunge il modello base secondo il margine prestabilito (−1,560 [−2,267;−0,854]). Nel rallentamento non supera il criterio di vantaggio sul modello (+1,837 [0,904;2,770], richiesto limite >+1) e resta sotto l'attesa (−2,075 [−2,865;−1,285]). Passano non inferiorità rispetto al diretto con stessa correzione, stabilità e contabilità. I controlli nuovi non dimostrano un miglioramento simultaneo nei due sensi.

## Riproduzione e dati

Sui due artefatti originali sono stati verificati SHA-256, copertura, univocità e conteggi. Rigiocando i sorgenti esatti con Node, `summary.json` e `world-ledgers.json` coincidono byte per byte con l'artefatto per entrambi i run. Il file per mondo è dentro ciascuno ZIP, inalterato. Gli intervalli sono calcolati sulla media per seme, non assumendo indipendenza tra tutte le offerte.

- LIFE168: `reports/life168-validation/source.zip`, 37905 byte, artefatto 16798803859, SHA-256 `2e5b8ed6ac6ce6307885768f6cce2a326de9c7fb6b7420ce6335bff6b7043333`.
- LIFE169: `reports/life169-validation/source.zip`, 61578 byte, artefatto 16800015252, SHA-256 `d60e185a0f736114356104b6b45d4b0d039ef96da7b8fd467371c82f4de88b6e`.

## Decisione

Non promuovere o ritoccare soglie. Prima di progettare una nuova guardia, separare il ritardo informativo dai falsi allarmi. In un prossimo test isolato a semi nuovi, misurare opportunità perse e investimenti in perdita, separando gli intervalli prima/dopo le osservazioni informative; confrontare un rilevatore di cambiamento semplice con accesso allo stesso feedback e un oracolo separato puramente diagnostico. Mantenere i regimi stazionari come controllo per falsi allarmi. Non è un risultato sull'ecologia continua, su sopravvivenza o sicurezza motoria.
