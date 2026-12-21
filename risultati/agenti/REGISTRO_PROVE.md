# Registro delle prove di addestramento (studio di ablazione, capitolo risultati)

Valutazione sempre su 10 episodi fissi (seed 12345), costo vero senza tagli ne' scale.
Riferimenti: LQR -2,22; PI da solo -2,56 (campo velocita' +-6000 rpm; -2,19/-2,34 a +-3000).

| Prova | Cosa cambia | Intera (migliore) | Correzione (migliore) | Note |
|---|---|---|---|---|
| prova1 | base: esplorazione uniforme 5000 passi, rumore 0,1, correzione max 60 V, +-3000 rpm, 200k passi | -4,20 | -3,15 (PI -2,34) | oscillante; correzione peggiora il PI |
| prova2 | partenza neutra (ultimo strato x1e-3), rumore 0,05, correzione max 20 V, +-6000 rpm, 200k | -5,30 | = PI (mai migliorato) | errore a regime: l'agente smette di correggere |
| A | esplorazione neutra, costo tagliato a 10, divergenza 2 In pen. 10, rumore 0,1 (60k) | -4,93 | -2,42 | |
| B | A + ricompensa x10 | -4,68 | -2,59 | |
| C | A con esplorazione uniforme, rumore 0,05 | -4,42 | | |
| D | costo tagliato a 1, pen. 1, rumore 0,2 | -5,15 | | |
| E | come A + errore nell'osservazione x10 | -4,68 | -2,47 | correzione appena sotto il PI |
| F | E + lr 1e-4 | -4,89 | | |
| G | E + ricompensa x10 | -5,37 | -2,68 | |
| H | errore nell'osservazione x30 | -4,94 | | |

| idea1 | correzione sopra l'LQR (max 20 V), config. E, 300k; nominale e induttanza a caso 1-1,6 | | nominale: mai meglio dell'LQR; rand: reale -2,548 (LQR -2,566) a passo 135k, nominale -2,296 | primo segno: robustezza contro prestazione |
| idea2 | idea1 + critico informato dal Riccati (Q_LQR scontato + rete residua), 300k | | nominale: parte dall'LQR e peggiora (reale fino a -2,86); rand: reale in salita fino a -2,539 a 295k (LQR -2,566, +1%), nominale -2,256 (LQR -2,220, -1,6%) | sulla media nominale+reale nessun punto batte l'LQR: la politica salvata e' quella iniziale (= LQR) |
| lunghe | config. E, 600k, seed 0 | -3,54 (FALSO, vedi sotto) | -2,281 (PI -2,561, LQR -2,220); reale -2,644 | correzione: 11% meglio del PI, errore a regime 1,5-2,5% In |

**Errore di valutazione trovato 15/12.** In validazione (`vero=True`) un episodio che diverge si chiudeva senza penalita': divergere dopo pochi passi costava meno che controllare bene, e il salvataggio sceglieva la politica che diverge prima. La versione intera lunga diverge in 10 episodi su 10 dopo 3-9 passi: il suo -3,54 (e i valori "intera" delle prove precedenti) non misura un controllo. Correzione e residuo LQR non sono toccati (0 divergenze su 10, nominale e reale). Corretto in `ambiente.py`: in valutazione i passi mancanti pagano la corrente al limite (LIM_DIV^2 per passo). Le prove intera con seed 1 e 2 sono ripartite col codice corretto.

**Scenari con gli agenti** (`scenari_agenti.py`, figura `risultati/scenari_agenti.png`), costo del singolo episodio:

| Scenario | PI | LQR | TD3 intera | TD3 correzione | TD3 residuo LQR (rand., anche Riccati) |
|---|---|---|---|---|---|
| 1) 0,5 In, fermo | 0,748 | 0,721 | diverge | 0,783 | 0,721 |
| 2) In, 3000 rpm | 3,196 | 2,895 | diverge | 3,011 | 2,895 |
| 3) In, 3000 rpm, reale | 4,926 | 3,328 | diverge | 3,441 | 3,328 |
| 4) -In -> +In, 6000 rpm, reale | 48,12 | 16,75 | diverge | 19,01 | 16,67 |

Conclusione prove1-prove2 (60k passi): nessun accorgimento porta la versione intera sotto ~-4,4 (LQR -2,22); la correzione oscilla attorno al PI (-2,56), al meglio -2,42.

## Fonti delle soluzioni provate (PDF in `Master AI\Tesi\bibliografia`, salvo dove indicato)

| Soluzione | Fonte |
|---|---|
| TD3: doppio critico, ritardo dell'attore, rumore sul bersaglio, fase iniziale di esplorazione | Fujimoto et al. 2018 (in `Controllo\Intelligenza Artificiale`) |
| Memoria di esperienza, reti bersaglio, rumore di esplorazione, ultimo strato inizializzato quasi a zero (partenza neutra) | Lillicrap et al. 2016 (DDPG), par. 7 |
| Taglio della ricompensa | Mnih et al. 2013/2015 (DQN) |
| Scala della ricompensa, piu' seed, riproducibilita' | Henderson et al. 2018 |
| Normalizzazione e scala delle osservazioni | Andrychowicz et al. 2021 |
| Correzione sopra il PI (politica residua) | Johannink et al. 2019; Silver et al. 2018 |
| Parametri dell'impianto casuali (induttanza) | Peng et al. 2018 |
| Ambiente motore per RL | Traue et al. 2022 (GEM) |
| LQR come banco di prova dell'RL | Recht 2019 (in `Controllo\Intelligenza Artificiale`) |
| SAC, PPO (alternative) | Haarnoja et al. 2018; Schulman et al. 2017 |
- Figura curve: risultati/curve_tesi.png (curve_tesi.py): critico Riccati tiene il nominale piu' vicino all'LQR e, con induttanza casuale, il reale sale sopra l'LQR negli ultimi 50k passi.

## Tre semi (15/12 pomeriggio), `curve_semi.py` -> `risultati/curve_semi.png/json`

Valore finale = media delle ultime 10 valutazioni (ultimi 50k passi), media ± dev. std sui semi.

| Versione | Nominale | Reale |
|---|---|---|
| PI / LQR | -2,561 / -2,220 | -4,411 / -2,566 |
| Correzione sul PI (lungo, s0-s2) | -2,358 ± 0,027 | -2,739 ± 0,040 (2 semi) |
| Residuo LQR rand. (idea1 s0 + s1, s2) | -2,352 ± 0,026 | -2,589 ± 0,034 |
| Critico Riccati rand. (idea2 s0 + s1, s2) | -2,285 ± 0,013 | -2,560 ± 0,016 |
| Correzione sul PI, attore 32x32 (s0) | -2,301 | -2,659 |

Il +1% sull'LQR del seme 0 col critico Riccati NON si conferma: sul reale pari all'LQR, sul nominale -3%. Risultato vero: critico Riccati = agente migliore e meta' dispersione. Attore 32x32 = stesse prestazioni con 45 volte meno operazioni.
