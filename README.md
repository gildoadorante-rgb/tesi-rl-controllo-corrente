# Reinforcement Learning applicato al controllo di azionamenti elettrici industriali

Codice della tesi del Master universitario di I livello in AI Engineering (Università Telematica e-Campus, A.A. 2025/2026), relatore Prof. Michele Bernardini. Autore: Gildo Adorante.

Il codice confronta, sull'anello di corrente di un motore sincrono a magneti permanenti campionato a 125 µs, tre regolatori: PI, LQR incrementale e agenti TD3 (politica intera e correzione appresa sopra PI o LQR, anche con critico informato dal Riccati).

## Contenuto

| File | Cosa fa |
|---|---|
| `modello.py` | modello del motore in d/q, discretizzazione, saturazione della tensione |
| `controllori.py` | PI e LQR incrementale |
| `tara_lqr.py` | taratura dei pesi dell'LQR |
| `ambiente.py` | ambiente di addestramento (osservazioni, costo, episodi) |
| `td3.py` | agente TD3 (attore, critici, memoria) |
| `critico_riccati.py` | critico informato dal Riccati (valore LQR + rete residua) |
| `addestra.py` | addestramento degli agenti |
| `verifica_base.py`, `confronto_tarature.py` | confronto PI e LQR |
| `curve_apprendimento.py`, `curve_semi.py`, `curve_tesi.py` | curve di apprendimento su più semi |
| `scenari_agenti.py` | confronto degli agenti negli scenari della tesi |
| `validazione_bode.py`, `validazione_bode_reale.py`, `validazione_misura.py` | validazione del modello contro misure al banco |
| `risultati/` | risultati (json, figure) e agenti addestrati (`agenti/*.pt`), con il registro delle prove |

Le misure al banco usate dagli script di validazione (`misure/`) non sono incluse nel repository.

## Requisiti

Python 3.12, numpy 2.4, scipy 1.17, matplotlib 3.10, PyTorch 2.15 (CPU). Gli script si lanciano dalla cartella del repository, ad esempio `python verifica_base.py`.
