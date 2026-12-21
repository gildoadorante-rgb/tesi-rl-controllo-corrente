"""Riepilogo sui semi (15/12): per ogni versione, ritorno di validazione finale
(media delle ultime 10 valutazioni, cioe' gli ultimi 50k passi) e migliore,
nominale e reale, come media e deviazione standard sui semi; figura con la
curva media e la fascia fra minimo e massimo dei semi.
-> risultati/curve_semi.png, risultati/curve_semi.json"""
import json, os, warnings, numpy as np
warnings.filterwarnings("ignore", category=RuntimeWarning)   # seme 0 della correzione senza curva reale
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
A = "risultati/agenti/"
GRUPPI = [   # nome, file dei semi, colore, tratto
    ("PI + correzione appresa", [A + f"td3_correzione_lungo_s{s}.json" for s in range(3)], "#f47230", "-"),
    ("LQR + correzione appresa (rand.)", [A + "idea1/td3_residuo_lqr_rand_idea_s0.json"] + [A + f"td3_residuo_lqr_rand_idea_s{s}.json" for s in (1, 2)], "#257de0", "-."),
    ("LQR + correzione e critico Riccati (rand.)", [A + "idea2/td3_residuo_lqr_rand_riccati_s0.json"] + [A + f"td3_residuo_lqr_rand_riccati_s{s}.json" for s in (1, 2)], "#00b894", "-."),
]
out = {}; fig, ax = plt.subplots(1, 2, figsize=(14, 5)); rif = None
for nome, files, c, ls in GRUPPI:
    cur = [json.load(open(f)) for f in files if os.path.exists(f)]
    if not cur: continue
    rif = cur[0]["riferimenti"]; r = {"semi": len(cur)}
    for j, lab in ((1, "nominale"), (2, "reale")):
        serie = [np.array([p[j] if len(p) > j else np.nan for p in d["curva"]]) for d in cur]
        n = min(len(s) for s in serie); M = np.array([s[:n] for s in serie]); k = np.array([p[0] for p in cur[0]["curva"][:n]])/1e3
        fin = np.nanmean(M[:, -10:], axis=1); best = np.nanmax(M, axis=1)
        r[lab] = dict(finale_media=float(np.nanmean(fin)), finale_std=float(np.nanstd(fin)), migliore_media=float(np.nanmean(best)),
                      finale_semi=[round(float(x), 3) for x in fin])
        if np.isnan(M).all(): continue
        ax[j-1].plot(k, np.nanmean(M, axis=0), color=c, ls=ls, lw=2, label=nome)
        ax[j-1].fill_between(k, np.nanmin(M, axis=0), np.nanmax(M, axis=0), color=c, alpha=.15, lw=0)
    out[nome] = r
for a, (l, p), t in ((ax[0], ("LQR", "PI"), "modello nominale"), (ax[1], ("LQR_reale", "PI_reale"), "impianto reale (L x 1,4)")):
    a.axhline(rif[l], color="k", ls="--", lw=1.4, label="LQR"); a.axhline(rif[p], color="#555555", ls=":", lw=1.6, label="PI")
    a.set_title(t, fontsize=11); a.set_xlabel("passi di addestramento [migliaia]"); a.grid(alpha=.25)
    for sp in ("top", "right"): a.spines[sp].set_visible(False)
ax[0].set_ylim(-3.0, -2.1); ax[1].set_ylim(-3.0, -2.45)
ax[0].set_ylabel("ritorno medio su 10 episodi\n(piu' vicino a zero = meglio)")
h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=5, fontsize=9, frameon=False,
    title="linea = media dei semi; fascia = minimo-massimo; tratto-punto = induttanza casuale in addestramento", title_fontsize=9)
fig.tight_layout(rect=(0, .12, 1, 1)); fig.savefig("risultati/curve_semi.png", dpi=130)
out["riferimenti"] = rif; json.dump(out, open("risultati/curve_semi.json", "w"), indent=1); print(json.dumps(out, indent=1))
