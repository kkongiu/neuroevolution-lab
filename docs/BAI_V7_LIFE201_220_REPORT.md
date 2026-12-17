# BioMatter V7 — conclusioni LIFE201–220

**Ciclo completato. Nessun nuovo modello promosso.** Nel simulatore, navigazione e memoria sono utili in compiti ben delimitati. Non abbiamo dimostrato che combinarle dia un vantaggio energetico robusto quando il segnale manca a lungo o il cibo cambia posto. Il riferimento del ciclo resta il decisore diretto congelato; l’esperimento finale non è un via libera per sostituirlo.

## Che cosa abbiamo imparato
- **LIFE201–205, riferimento e componenti.** Il decisore diretto è un controllo forte. Il segnale locale può dare vantaggio subito dopo un cambio. Segnale e pianificazione non sommano automaticamente i benefici; la pianificazione condizionata e la memoria ridotta non hanno giustificato una sostituzione.
- **LIFE206–210, scoperta e memoria.** Senza mappa, una ricerca sistematica trova più siti di un percorso rimescolato, ma non raggiunge il controllo a mappa nota. Memorizzare siti fissi aiuta a ritrovarli e a mangiare di più; il vantaggio non è dimostrato quando si spostano, né rispetto al controllo di memoria breve in LIFE208. Più raccolta non ha reso positivo il bilancio energetico.
- **LIFE211–214, movimento e ostacoli.** Le prove mirate hanno migliorato sterzata, adattamento motorio e navigazione con ostacoli. LIFE214 ha raggiunto 384 obiettivi su 384; nel sottogruppo intermittente 192/192 contro 2/192 senza memoria e 174/192 con motore fisso. Era una prova con posizione esatta e ricerca guidata, non esplorazione libera.
- **LIFE215–219, ritorno al simulatore nativo.** Il richiamo migliora la raccolta con interruzioni brevi, ma non risolve saldo energetico e contatti. Con interruzioni lunghe il vantaggio non è robusto. Il bandit ha effettivamente appreso durante la prova, ma non ha battuto i controlli. LIFE219 non ha dimostrato un guadagno del richiamo rispetto alla più semplice memoria relativa.
- **LIFE220, conferma su scenari non usati per tarare.** 480 episodi su una geometria nota e due nuove; 8/20 criteri superati. Con interruzioni brevi il richiamo batte il nativo, ma non i tre controlli alternativi. Con interruzioni lunghe non supera il nativo. Saldi medi nelle due geometrie nuove −78,84 e −135,74, pur con tutti i fondatori vivi a 120 secondi.

## Quanto possiamo concludere

32.912 episodi simulati nelle venti fasi, su disegni differenti: non sono repliche indipendenti di un unico trattamento. Nessun esperimento su animali vivi. L’ultima prova non misura sostenibilità a lungo termine né il traguardo del 25% di esplorazione sprecata in meno. LIFE216 ha mostrato lievi divergenze tra runtime su costo e contatti; LIFE220 è stato verificato ricalcolando le statistiche dai dati CI originali, non fingendo una ripetizione identica su un altro sistema.

**Decisione:** chiusura del ciclo a LIFE220, nessun LIFE221, merge o promozione. Se si riaprirà il progetto, la priorità che suggerisco è capire il saldo energetico e la misura dei contatti nel simulatore nativo prima di aggiungere altra memoria.

[Esito e audit LIFE220](BAI_LIFE220_V7_HOLDOUT_RESULT.md) · [Coordinazione LIFE214](BAI_LIFE214_COORDINATION_RESULT.md) · [Trasferimento LIFE218](BAI_LIFE218_NATIVE_TRANSFER_RESULT.md) · [Direzione LIFE219](BAI_LIFE219_DIRECTION_ABLATION_RESULT.md)
