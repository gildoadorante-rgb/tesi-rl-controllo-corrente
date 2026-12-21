"""Curve di apprendimento per la tesi (15/12): ritorno di validazione sul modello
nominale e sull'impianto reale (L x 1,4). Esclusa la versione intera finche' non
ci sono curve con la valutazione corretta (divergenza penalizzata).
-> risultati/curve_tesi.png"""
import json
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
A = "risultati/agenti/"
PROVE = [("TD3 correzione sul PI", A + "td3_correzione_lungo_s0.json", "#f47230", "-"),
         ("TD3 residuo LQR", A + "idea1/td3_residuo_lqr_idea_s0.json", "#257de0", "-"),
         ("TD3 residuo LQR (rand.)", A + "idea1/td3_residuo_lqr_rand_idea_s0.json", "#257de0", "-."),
         ("TD3 residuo LQR, critico Riccati", A + "idea2/td3_residuo_lqr_riccati_s0.json", "#00b894", "-"),
         ("TD3 residuo LQR, critico Riccati (rand.)", A + "idea2/td3_residuo_lqr_rand_riccati_s0.json", "#00b894", "-.")]
fig, ax = plt.subplots(1, 2, figsize=(14, 5)); rif = None
for n, f, c, ls in PROVE:
    d = json.load(open(f)); rif = d["riferimenti"]; cu = d["curva"]
    k = [p[0]/1e3 for p in cu]
    ax[0].plot(k, [p[1] for p in cu], color=c, ls=ls, lw=1.8, label=n)
    if len(cu[0]) > 2: ax[1].plot(k, [p[2] for p in cu], color=c, ls=ls, lw=1.8, label=n)
for a, (l, p), t in ((ax[0], ("LQR", "PI"), "modello nominale"), (ax[1], ("LQR_reale", "PI_reale"), "impianto reale (L x 1,4)")):
    a.axhline(rif[l], color="k", ls="--", lw=1.4, label="LQR"); a.axhline(rif[p], color="#555555", ls=":", lw=1.6, label="PI")
    a.set_title(t, fontsize=11); a.set_xlabel("passi di addestramento [migliaia]"); a.grid(alpha=.25)
    for sp in ("top", "right"): a.spines[sp].set_visible(False)
ax[0].set_ylim(-3.2, -2.1); ax[1].set_ylim(-3.2, -2.4)
ax[0].set_ylabel("ritorno medio su 10 episodi\n(piu' vicino a zero = meglio)")
h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=4, fontsize=9, title="colore = metodo; tratto-punto = induttanza casuale in addestramento", title_fontsize=9, frameon=False)
fig.tight_layout(rect=(0, .1, 1, 1)); fig.savefig("risultati/curve_tesi.png", dpi=130)
