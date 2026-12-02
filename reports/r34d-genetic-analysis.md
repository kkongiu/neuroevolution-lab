# R34D — Analisi genealogica e genetica R34C

Fonte: GitHub Actions run 46895794431, artifact 15613058987, quattro file ecosystem-r34c-*.json. Analisi dei record individuali, delle nascite e degli eventi di mutazione.

| Ambiente | Ragni iniziali | Durata (s) | Mosche nate | Ragni nati | Mosche vive finali | Ragni vivi finali | Generazione massima mosche | Generazione massima ragni | Nascite mutate mosche | Nascite mutate ragni |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A (48200) | 4 | 285.45 | 14 | 7 | 0 | 0 | 2 | 2 | 1 | 0 |
| A (48200) | 6 | 1200 | 11 | 28 | 1 | 4 | 2 | 2 | 1 | 2 |
| B (48301) | 4 | 1200 | 187 | 2 | 12 | 2 | 11 | 1 | 5 | 1 |
| B (48301) | 6 | 1200 | 74 | 24 | 5 | 6 | 5 | 2 | 2 | 0 |

## Osservazioni verificabili

- Con B e 4 ragni, tutte le 12 mosche finali hanno un unico hash genomico, e nessuna è un individuo nato con mutazione registrata. Non è prova di selezione purificante: i genomi dei figli non mutati possono coincidere con quelli dei fondatori, e l'analisi non isola età e ambiente.
- Con B e 4 ragni, sopravvivono due ragni con due hash genomici differenti; uno è nato con una mutazione al locus `neural:357`. La sua sopravvivenza individuale non dimostra che la mutazione sia vantaggiosa.
- Con B e 6 ragni, tutti i sei ragni finali condividono un hash genomico; nessuna nascita predatoria mutata è registrata.
- Con A e 6 ragni, due nascite predatorie mutate, ma nessuno dei quattro ragni finali è l'individuo nato con quelle mutazioni.
- Nell'esperimento A con quattro ragni l'estinzione di entrambe le specie è confermata dal campo `reason=extinction`.
- I quattro esperimenti condividono seed 42101; per ogni ambiente la comparazione 4 vs 6 ragni è abbinata, ma le traiettorie non sono repliche indipendenti. Alcuni eventi genetici identici ricompaiono in scenari diversi: non contarli come scoperte indipendenti.
- La generazione massima non equivale a prova di adattamento. La discendenza dei ragni raggiunge la generazione 2 in tre esperimenti su quattro, ma nessuno supera la 2.

## Limiti metodologici e prossimo test

1. Replicare su più seed indipendenti, mantenendo ambiente, densità di cibo, fisiologia e numero iniziale di ragni costanti.
2. Separare effetto dell'età e del tempo di nascita: confrontare individui della stessa coorte, non soltanto vivi vs morti al termine.
3. Per ogni mutazione misurare numero di discendenti, durata della vita, età alla prima riproduzione, energia acquisita e frequenza dell'allele nelle generazioni successive; distinguere loci neutri e loci con effetti.
4. Usare confronti controfattuali con stessi seed e condizioni iniziali, modificando soltanto la variante genetica, e stimare intervalli di incertezza.
5. Il modello non rappresenta ancora una vera ecologia dei ragni con ragnatela: `predator` è il ruolo ecologico, `ragno` è il nome descrittivo.
