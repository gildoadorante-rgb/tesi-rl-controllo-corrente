"""Curve di apprendimento di tutte le prove (studio delle casistiche).
python curve_apprendimento.py <cartella> [<cartella> ...]  -> risultati/curve_apprendimento.png"""
import sys, glob, json, os
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

cartelle = sys.argv[1:] or ["risultati/agenti"]
fig, ax = plt.subplots(1, 3, figsize=(18, 4.5), sharey=True)
rif = None
for c in cartelle:
    for f in sorted(glob.glob(os.path.join(c, "td3_*.json"))):
        d = json.load(open(f)); k, v = list(zip(*d["curva"]))[:2]; rif = d["riferimenti"]
        j = {"intera": 0, "correzione": 1, "residuo_lqr": 2}[d["versione"]]
        nome = os.path.basename(f)[4:-5].replace("intera", "").replace("correzione", "").strip("_")
        ax[j].plot(k, v, label=f"{os.path.basename(c)} {nome}", lw=1.3)
for j, t in enumerate(("tensione intera", "correzione sopra il PI", "correzione sopra l'LQR")):
    ax[j].axhline(rif["LQR"], color="k", ls="--", lw=1.2, label="LQR")
    ax[j].axhline(rif.get("PI") or -2.561, color="gray", ls=":", lw=1.2, label="PI")
    ax[j].set_title(t); ax[j].set_xlabel("passi di addestramento"); ax[j].grid(alpha=.3); ax[j].legend(fontsize=7)
    ax[j].set_ylim(-10, -1.5)
ax[0].set_ylabel("ritorno medio su 10 episodi (piu' alto = meglio)")
fig.tight_layout(); fig.savefig("risultati/curve_apprendimento.png", dpi=120); print("ok")
