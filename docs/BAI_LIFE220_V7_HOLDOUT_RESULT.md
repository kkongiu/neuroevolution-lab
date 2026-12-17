# LIFE220 — verifica finale su due geometrie nuove

**8 criteri su 20 superati. Nessuna promozione.** Il richiamo spaziale a sei secondi batte il comportamento nativo con segnale brevemente intermittente, ma non supera in modo dimostrato i controlli più semplici o il bandit. Con interruzioni lunghe non batte neppure il nativo secondo il criterio predefinito.

## Protocollo ed esiti

480 episodi simulati, 576.000 decisioni, 120 s simulati per episodio e due fondatori. Sedici semi nuovi appaiati, tre geometrie (una nota, due nuove), due intermittenze e cinque strategie congelate. Stesso calendario di cibo per strategie e intermittenze, a parità di seme e geometria. Riproduzione e predazione escluse. Le medie qui sotto riguardano le due geometrie nuove; gli intervalli sono appaiati per seme sulle due geometrie.

| Misura | Interruzioni brevi | Interruzioni lunghe |
|---|---:|---:|
| Pasti medi con richiamo | 8,41 | 1,91 |
| Guadagno/costo con richiamo | 0,495 | 0,101 |
| Saldo energetico con richiamo | −78,84 [−108,07; −49,62] | −135,74 [−144,77; −126,70] |
| Sopravvivenza osservata a 120 s | 100% | 100% |
| Mantiene almeno l’85% del riferimento | Sì | Non dimostrato |
| Contatti entro il margine | Non dimostrato | Non dimostrato |
| Migliora almeno del 5% sul nativo | Sì | Non dimostrato |
| Migliora almeno del 5% su memoria breve, relativa o bandit | No, per tutti e tre | No, per tutti e tre |

I quattro controlli strutturali sono passati (griglia, contabilità energetica, calendario e geometrie); tre criteri sostanziali su otto con interruzioni brevi, uno su otto con interruzioni lunghe. Con interruzioni brevi il limite inferiore appaiato di richiamo meno 1,05 × nativo è +0,154; il limite superiore per l’aumento dei tick di contatto è +749,4 rispetto al margine +5. Il saldo negativo impedisce di leggere la sopravvivenza breve come sostenibilità. La riduzione del 25% dell’esplorazione sprecata resta non misurata: nessuna metrica sostitutiva è stata fatta passare per una misura diretta.

## Riproducibilità

[Protocollo](BAI_LIFE220_V7_HOLDOUT_PROTOCOL.md) · [Run originale](https://github.com/kkongiu/neuroevolution-lab/actions/runs/49965010344) · [Riepilogo](../reports/life220/summary.json) · [Manifest](../reports/life220/artifact-manifest.json).

Ricalcolati dall’artefatto CI 240 valori medi, 72 contrasti, 2 intervalli di trasferimento e 8 intervalli assoluti. Verificati singolarità della griglia, bilanci per fondatore, calendario e geometria, 576.000 decisioni e tutte le soglie. È un audit dei dati originali, non un replay byte per byte su un runtime diverso.
