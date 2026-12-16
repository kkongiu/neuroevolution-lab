# BioMatter LIFE194–200 — bilancio finale

**Conclusione: nessuna promozione.** LIFE200 supera 7 criteri preregistrati su 11 in 5.120 simulazioni su 64 semi indipendenti e scenari non usati per sviluppare il candidato. Il vantaggio della memoria appresa per sito si ripete; il controllore integrato non batte la strategia diretta con pari informazione. Il mandato termina qui: nessuna LIFE201, integrazione in FlyLoop/F65 o promozione.

## LIFE200: confronti che decidono l'esito

Unità: energia netta per tick previsto, intervallo al 95% appaiato per seme, salvo dove specificato. Positive significa vantaggio del primo braccio.

| Confronto | Differenza | Intervallo |
|---|---:|---:|
| Integrato − diretto informato, ambienti non omogenei | −0,01822 | [−0,02208; −0,01437] |
| Integrato − regola della visita più lontana nel tempo | +0,01920 | [+0,01403; +0,02437] |
| Integrato − senza memoria appresa per sito | +0,04813 | [+0,04004; +0,05622] |
| Integrato − senza segnale locale | −0,00688 | [−0,01034; −0,00342] |
| Integrato − diretto, recupero nei primi 120 tick dal cambio | +0,00544 | [−0,01136; +0,02224] |
| Diretto − diretto con prior fisso | +0,03418 | [+0,02793; +0,04042] |
| Diretto − diretto con memoria congelata, primi 120 tick | −0,00047 | [−0,01164; +0,01070] |
| Diretto − diretto senza segnale | +0,00353 | [+0,00072; +0,00633] |

La memoria appresa serve rispetto a un prior uniforme che conserva comunque il tempo dall'ultimo raccolto. Non è altrettanto dimostrata l'utilità di continuare ad aggiornare i ricordi subito dopo un cambio. Il segnale debole aiuta il metodo diretto ma peggiora quello integrato in questo banco: non generalizzare a tutti i sensori o controller. Il pacchetto di riserva non ha ridotto lo stress energetico e costa −0,03595 unità rispetto alla sua rimozione [−0,04213; −0,02978]; questa rimozione muove più di una decisione insieme. Tutte le prove sono sopravvissute: nessun vantaggio di sopravvivenza osservato. Nel placebo l'integrato rispetta il margine di non inferiorità contro la regola semplice, non dimostra equivalenza. Contabilità energetica, limite di passo e prefisso di osservazioni condiviso verificati.

## Le sette tappe (14.368 prove)

| Tappa | Criteri | Esito |
|---|---:|---|
| [LIFE194](BAI_LIFE194_PLANNING_GATE_RESULT.md) | 8/8 | In 1D pianificare selettivamente batte la regola semplice nei mondi eterogenei, evitando quasi tutta la ricerca nel nullo; lo sham non si è mai attivato. |
| [LIFE195](BAI_LIFE195_SHIFT_GATE_RESULT.md) | 8/9 | Il filtro rapido aiuta dopo una vera inversione, ma fallisce il margine di stabilità; nessun vantaggio separato del controllo d'accordo. |
| [LIFE196](BAI_LIFE196_DYNAMIC_HORIZON_RESULT.md) | 6/10 | L'orizzonte variabile non raggiunge il risparmio fissato e perde contro il filtro rapido nella fase iniziale post-cambio. |
| [LIFE197](BAI_LIFE197_GEOMETRY_TRANSFER_RESULT.md) | 8/8 | Il vantaggio sul semplice si trasferisce a nuove spaziature 1D note; il layout asimmetrico, isolato, è inconclusivo. |
| [LIFE198](BAI_LIFE198_NAVIGATION_2D_RESULT.md) | 6/7 | Con avanzamento 2D reale nel banco, pianificare due tappe non batte scegliere una sola tappa a parità di informazione. |
| [LIFE199](BAI_LIFE199_INTEGRATED_2D_RESULT.md) | 6/9 | La memoria per sito aiuta; il candidato completo resta dietro al diretto. |
| LIFE200 | 7/11 | Il holdout conferma il contributo della memoria e lo svantaggio del candidato rispetto al diretto. |

## Cosa resta non dimostrato

L'ecologia 2D di prova usa siti noti, moto a velocità limitata e regole artificiali di ricrescita e percezione. Non verifica esplorazione senza mappa, interazioni fra organismi, apprendimento del movimento o sicurezza e costo computazionale nel simulatore originale. La migliore base emersa **per questo banco** è la scelta diretta con memoria per sito, non un nuovo controllore pronto da adottare. Per l'obiettivo originario manca un confronto preregistrato nel simulatore continuo originale con controlli convenzionali forti, bilancio di risorse equo e criteri di sopravvivenza e sicurezza motoria.

Fonte fissata: 6441351b4ca250748ce3286d1a89e2b7a7661ff0. [Esecuzione sperimentale](https://github.com/kkongiu/neuroevolution-lab/actions/runs/49689934278) e Validation 49689934216 riuscite. Artefatto ZIP 16948414009, SHA-256 197f8881c31bc404b41176740043726a127e264bc2f4c800f60d542514fd9614. Conservati originale, aggregato, impronte e verifica indipendente. Aggregato riprodotto byte per byte. Nelle righe, differenze solo nei pesi del prefisso, al massimo 2,78×10⁻¹⁷, confrontando il replay Node 24 con il workflow Node 22; gli altri campi coincidono esattamente. Ricalcolati indipendentemente tutti i 15 intervalli e gli 11 criteri.
