"""Figura per la tesi (15/12): Bode misurati contro modello nominale e contro
modello "reale" (L x 1,4, guadagno d'anello al 70%), una colonna per banda.
Riusa dati e funzioni di validazione_bode.py senza rieseguirlo."""
import glob, json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from modello import TS, Motore, simula
from controllori import PI
import importlib.util, sys, types
src = open("validazione_bode.py", encoding="utf-8").read().split("fig, (a1, a2)")[0]
vb = types.ModuleType("vb"); exec(src, vb.__dict__)          # solo DIR, frf, liscia
m = Motore(); KL = 1.4; FMAX = 700      # oltre ~700 Hz la misura cala per effetti non modellati
fig, ax = plt.subplots(2, 3, figsize=(15, 6.5), sharex=True); out = {}
for j, bw in enumerate((500, 600, 700)):
    nome = sorted(glob.glob(vb.DIR + f"AnelloCorrente{bw}HzBDW*.OSC"))[0]
    d = np.loadtxt(nome); dt = (d[1, 0] - d[0, 0])*1e-3; r, y = d[:, 1], d[:, 2]
    f, H = vb.liscia(*vb.frf(r, y, dt))
    n = int(round(dt/TS)); rif = np.zeros((len(r)*n, 2)); rif[:, 1] = np.repeat(r, n)
    ax[0, j].semilogx(f, 20*np.log10(np.abs(H)), "o", ms=4, color="#222222", label="misura")
    ax[1, j].semilogx(f, np.degrees(np.unwrap(np.angle(H))), "o", ms=4, color="#222222")
    for lab, kl, c, ls in (("modello nominale", 1., "#f47230", "--"), (f"modello reale (L x 1,4)", KL, "#257de0", "-")):
        I, _ = simula(PI(m, bw=bw), rif, m.variato(kL=kl), 0.)
        fm, Hm = vb.liscia(*vb.frf(r, I[::n, 1], dt))
        ax[0, j].semilogx(fm, 20*np.log10(np.abs(Hm)), ls, color=c, lw=2, label=lab)
        ax[1, j].semilogx(fm, np.degrees(np.unwrap(np.angle(Hm))), ls, color=c, lw=2)
        k = min(len(f), len(fm)); s = f[:k] < FMAX
        em = np.sqrt(np.mean((20*np.log10(np.abs(H[:k][s]/Hm[:k][s])))**2))
        ef = np.sqrt(np.mean(np.degrees(np.angle(H[:k][s]/Hm[:k][s]))**2))
        out[f"{bw} | {lab}"] = dict(err_modulo_dB=round(float(em), 2), err_fase_gradi=round(float(ef), 1))
    ax[0, j].set_title(f"banda di progetto {bw} Hz", fontsize=10); ax[1, j].set_xlabel("frequenza [Hz]")
    ax[0, j].set_ylim(-30, 6)
    for a in ax[:, j]:
        a.grid(alpha=.25, which="both")
        for sp in ("top", "right"): a.spines[sp].set_visible(False)
ax[0, 0].set_ylabel("modulo [dB]"); ax[1, 0].set_ylabel("fase [gradi]")
h, l = ax[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=10)
fig.tight_layout(rect=(0, .06, 1, 1)); fig.savefig("risultati/validazione_bode_reale.png", dpi=130)
json.dump(out, open("risultati/validazione_bode_reale.json", "w"), indent=1); print(json.dumps(out, indent=1))
