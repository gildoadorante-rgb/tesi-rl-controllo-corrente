"""Confronto PI, LQR e agenti TD3 sui 4 scenari della tesi (15/12).
Gli scenari girano nell'ambiente di addestramento (stessa dinamica, saturazione
e costo), partendo in equilibrio dal riferimento iniziale.
Uscite: risultati/scenari_agenti.png, risultati/scenari_agenti.json."""
import os, sys, json, numpy as np, torch
os.environ.setdefault("OBS_E", "10")       # configurazione con cui sono addestrati gli agenti
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from ambiente import Ambiente, DU_MAX, RHO
from controllori import LQRv
from td3 import rete

KL_REALE = 1.4
A = "risultati/agenti/"
AGENTI = {   # nome in figura: (file della politica, versione)
    "TD3 tensione intera": (A + "td3_intera_lungo_s0.pt", "intera"),
    "TD3, PI + correzione appresa": (A + "td3_correzione_lungo_s0.pt", "correzione"),
    "TD3, LQR + correzione appresa (rand.)": (A + "idea1/td3_residuo_lqr_rand_idea_s0.pt", "residuo_lqr"),
    "TD3, LQR + correzione e critico Riccati (rand.)": (A + "idea2/td3_residuo_lqr_rand_riccati_s0.pt", "residuo_lqr"),
}
COL = ["#257de0", "#f47230", "#00b894", "#f2a600"]       # palette categorica validata (4 slot)


def politica(file, ver):
    n = 9 if ver == "intera" else 11; att = rete(n, 2, uscita=torch.nn.Tanh())
    att.load_state_dict(torch.load(file)); att.eval()
    return lambda o: att(torch.as_tensor(o).unsqueeze(0))[0].detach().numpy()


def episodio(ver, c, pol=None, lqr=False):
    e = Ambiente(ver, vero=True); o = e.reset(**c); I = [e.i.copy()]; U = []; J = 0.; f = False
    if lqr: l = LQRv(e.m, RHO); l.reset(e.we, e.u_app)
    while not f:
        if lqr: u = l.passo(e.i, e.r1); a = (u - e.oss.u)/DU_MAX
        else: a = pol(o) if pol else np.zeros(2)
        o, r, f, div = e.step(a); J += r; I.append(e.i.copy()); U.append(e.oss.u.copy())
        if lqr: l.applicata(e.oss.u)
    return np.array(I), np.array(U), -J, bool(div)


def metriche(I, r0, r1, In):
    q = (I[:, 1] - r0[1])/(r1[1] - r0[1]); fuori = np.where(np.abs(q - 1) > .02)[0]
    return dict(sovra_pc=100*(q.max() - 1), assest_ms=(fuori[-1] + 1)*.125 if len(fuori) else 0.,
                errore_5ms_pc=100*np.abs(I[40:] - r1).max()/In if len(I) > 40 else np.inf, id_max_A=np.abs(I[:, 0] - r1[0]).max())


if __name__ == "__main__":
    e0 = Ambiente(); m = e0.m; wn = m.we_nom; In = m.In
    SC = {"1) 0,5 In, fermo": dict(we=0., r0=[0, 0], r1=[0, .5*In], kL=1.),
          "2) In, 3000 rpm": dict(we=wn, r0=[0, 0], r1=[0, In], kL=1.),
          "3) In, 3000 rpm, impianto reale": dict(we=wn, r0=[0, 0], r1=[0, In], kL=KL_REALE),
          "4) -In -> +In, 6000 rpm, impianto reale": dict(we=2*wn, r0=[0, -In], r1=[0, In], kL=KL_REALE)}
    pols = {n: politica(f, v) for n, (f, v) in AGENTI.items() if os.path.exists(f)}
    fig, ax = plt.subplots(2, 4, figsize=(17, 7), sharex=True); out = {}
    t = np.arange(161)*.125
    for j, (s, c) in enumerate(SC.items()):
        r0, r1 = np.array(c["r0"], float), np.array(c["r1"], float); lim = []
        ax[0, j].plot(t, np.full_like(t, r1[1]), color="#888888", lw=1, ls=":", label="riferimento")
        corse = [("PI", "correzione", None, False, "#555555", "-"), ("LQR", "intera", None, True, "#000000", "--")]
        corse += [(n, AGENTI[n][1], pols[n], False, COL[k], "-") for k, n in enumerate(AGENTI) if n in pols]
        for n, ver, p, lq, col, ls in corse:
            I, U, J, div = episodio(ver, c, p, lq); M = dict(costo=J, divergenza=div, **metriche(I, r0, r1, In))
            out[f"{s} | {n}"] = {k: float(v) for k, v in M.items()}
            print(f"{s:42s}{n:42s}", "  ".join(f"{k}={v:.3f}" for k, v in M.items()), flush=True)
            z = 5 if n == "LQR" else 3        # l'LQR sopra: gli agenti sul residuo gli coincidono
            for q, a_ in ((1, ax[0, j]), (0, ax[1, j])):
                a_.plot(t[:len(I)], I[:, q], color=col, ls=ls, lw=2 if n in pols else 1.6, label=n, zorder=z)
                if div: a_.plot(t[len(I)-1], I[-1, q], "x", color=col, ms=9, mew=2, zorder=6)
            if n in ("PI", "LQR"): lim.append(I)
        L = np.vstack(lim); g = .25*In        # scala sui riferimenti: le curve divergenti escono dal riquadro
        ax[0, j].set_ylim(L[:, 1].min() - g, L[:, 1].max() + g); ax[1, j].set_ylim(L[:, 0].min() - g, L[:, 0].max() + g)
        ax[0, j].set_title(s, fontsize=10); ax[1, j].set_xlabel("tempo dal gradino [ms]")
        for a_ in ax[:, j]:
            a_.grid(alpha=.25); a_.set_xlim(0, 5)
            for sp in ("top", "right"): a_.spines[sp].set_visible(False)
    ax[0, 0].set_ylabel("iq [A]"); ax[1, 0].set_ylabel("id [A]")
    h, l = ax[0, 0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], color="k", marker="x", ls="", ms=8, mew=2)); l.append("divergenza (episodio chiuso)")
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, .09, 1, 1)); fig.savefig("risultati/scenari_agenti.png", dpi=130)
    json.dump(out, open("risultati/scenari_agenti.json", "w"), indent=1)
