"""Confronto modello contro gradini di Id misurati sul motore reale (2019).

Misure: misure/gradini/TimeResponse*.OSC, colonne
tempo [ms], Id rif [A], Id misurata [A], passo 125 us, motore fermo.
Regolatore di allora (CurrentRegulator.m): Kp = Ls/(4 d^2 Ts/2), Ti = Ls/Rs
con Rs = 0.77 ohm, Ls = 2.4 mH, d = 0.8.
"""
import json, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from modello import TS, Motore, simula
from controllori import PI

DIR = "misure/gradini/"  # misure al banco, non incluse nel repository


class PIfisso(PI):
    def __init__(self, m, Kp, Ki):
        self.m, self.Kp, self.Ki = m, Kp, Ki


def gradini(nome):
    d = np.loadtxt(DIR + nome)
    r, y = d[:, 1], d[:, 2]
    su = np.where(np.diff(r) > 0.5)[0] + 1
    seg = [y[k-2:k+40] for k in su if k+40 < len(y)]
    return np.mean(seg, axis=0), len(seg), r[su[0]]


def metriche(y, a):
    k0 = 2
    sovra = (y.max()/a - 1)*100
    salita = (np.argmax(y[k0:] >= 0.9*a))*TS*1e6
    return dict(sovra_pc=round(sovra, 1), salita90_us=salita)


Rd, Ld, d = 0.77, 2.4e-3, 0.8
Kp = Ld/(4*d**2*TS/2); Ki = Kp*Rd/Ld
m = Motore()
out = {"Kp": Kp, "Ki": Ki}
fig, ax = plt.subplots(figsize=(7, 4))
for nome, et in [("TimeResponse.OSC", "misura"), ("TimeResponse1.OSC", "misura senza comp. tempi morti")]:
    y, n, a = gradini(nome)
    t = (np.arange(len(y)) - 2)*TS*1e3
    ax.plot(t, y, "o-", ms=3, label=f"{et} (media {n} gradini)")
    out[et] = metriche(y, a) | {"n": n}
rif = np.zeros((44, 2)); rif[2:, 0] = a
for kL, et in [(1.0, "modello"), (2.4/2.785, "modello con L = 2,4 mH")]:
    I, _ = simula(PIfisso(m, Kp, Ki), rif, m.variato(kL=kL), 0.)
    ax.plot((np.arange(44) - 2)*TS*1e3, I[:, 0], "-", lw=2, label=et)
    out[et] = metriche(I[:, 0], a)
# taratura equivalente: Kp, Ki liberi, traccia del rif. anticipata di 1 campione
from scipy.optimize import minimize
y, n, a = gradini("TimeResponse.OSC")
def sim_eq(p):
    rif = np.zeros((46, 2)); rif[1:, 0] = a
    return simula(PIfisso(m, p[0], p[1]), rif, m, 0.)[0][:42, 0]
r = minimize(lambda p: np.sum((sim_eq(p) - y[:42])**2), [6, 2000], method="Nelder-Mead")
ax.plot((np.arange(42) - 2)*TS*1e3, sim_eq(r.x), "k--", lw=1.5,
        label=f"modello, guadagni stimati (Kp {r.x[0]:.1f}, Ti {r.x[0]/r.x[1]*1e3:.1f} ms)")
out["stima"] = dict(Kp=r.x[0], Ki=r.x[1], err_rms_A=float(np.sqrt(r.fun/42))) | metriche(sim_eq(r.x), a)
ax.set_xlabel("tempo [ms]"); ax.set_ylabel("Id [A]"); ax.grid(True); ax.legend(fontsize=8)
ax.set_title("Gradino di Id a motore fermo: misura contro modello")
fig.tight_layout(); fig.savefig("risultati/validazione_misura.png", dpi=130)
json.dump(out, open("risultati/validazione_misura.json", "w"), indent=1)
print(json.dumps(out, indent=1))
