"""Verifiche del modello, del PI e dell'LQR incrementale, con soluzioni
indipendenti, e confronto sui tre scenari (15/12)."""
import json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from modello import *
from controllori import *

m = Motore(); we = m.we_nom
KL_REALE = 1.4    # impianto "reale": guadagno d'anello ~70% (sweep misurati, validazione_bode.py)
P = json.load(open("risultati/pesi_lqr.json")); rho = P["rho"]
ok = lambda n, c, v="": print(("OK     " if c else "ERRORE ")+n, v)
print(f"coppia nominale {1.5*m.p*m.psi*m.In:.3f} Nm, targa {750/m.wm_nom:.3f}; tau {1e3*m.L/m.Rs:.2f} ms; "
      f"Umax {UMAX:.1f} V; fcem a 3000 rpm {we*m.psi:.1f} V")

# 1 modello discreto contro Runge-Kutta a passo fine
A, B, E = discreto(m, we); i0 = np.array([1., -2.]); u = np.array([20., 90.])
f = lambda i: np.array([(-m.Rs*i[0]+we*m.L*i[1]+u[0])/m.L, (-m.Rs*i[1]-we*m.L*i[0]-we*m.psi+u[1])/m.L])
i = i0.copy(); n = 2000; h = TS/n
for _ in range(n):
    a = f(i); b = f(i+h/2*a); c = f(i+h/2*b); d = f(i+h*c); i = i+h/6*(a+2*b+2*c+d)
err = np.abs(A@i0+B@u+E-i).max(); ok("modello discreto = integrazione fine", err < 1e-9, f"{err:.1e}")

# 2 LQR incrementale: Riccati contro iterazione di Bellman, costo simulato, stabilita'
K, Pm, (F, G, Q, R) = guadagno_lqr_v(m, we, rho); V = np.zeros((6, 6))
for _ in range(200000):
    Kv = np.linalg.solve(R+G.T@V@G, G.T@V@F); Vn = Q+F.T@V@(F-G@Kv)
    if np.abs(Vn-V).max() < 1e-15*max(1, np.abs(V).max()): break
    V = Vn
e = np.abs(K-Kv).max()/np.abs(K).max(); ok("LQR: Riccati = iterazione di Bellman", e < 1e-6, f"{e:.1e}")
z = np.array([.1, -.2, 5., -3., .5, 1.]); J = 0; zz = z.copy()
for _ in range(50000):
    v = -K@zz; J += zz@Q@zz+v@R@v; zz = F@zz+G@v
ok("LQR: costo simulato = s'Ps", abs(J/(z@Pm@z)-1) < 1e-6, f"{J/(z@Pm@z)-1:.1e}")
for w in (-we, 0, we):
    K, *_, (F, G, Q, R) = guadagno_lqr_v(m, w, rho); s = np.abs(np.linalg.eigvals(F-G@K)).max()
    ok(f"LQR stabile a we={w:.0f} rad/s", s < 1, f"|polo| max {s:.4f}")
for w in (0, we):     # anche sull'impianto reale, con i guadagni nominali
    K, *_ = guadagno_lqr_v(m, w, rho); F, G = aumentato_v(m.variato(kL=KL_REALE), w)
    ok(f"LQR nominale stabile sull'impianto reale a we={w:.0f}", np.abs(np.linalg.eigvals(F-G@K)).max() < 1)

# 3 scenari
Qe, _, Rr = pesi_v(m, rho)
def metriche(I, U, r, k0=8):
    e = r-I; du = np.diff(U, axis=0, prepend=U[:1]); s = r[-1, 1]
    q = I[k0:, 1]/s; t1 = np.argmax(q > .1); t9 = np.argmax(q > .9); fuori = np.where(np.abs(q-1) > .02)[0]
    J = np.einsum('ij,jk,ik', e, Qe, e)+np.einsum('ij,jk,ik', du, Rr, du)
    return dict(salita_us=(t9-t1)*125, sovra_pc=100*(q.max()-1), assest_ms=(fuori[-1]+1)*.125 if len(fuori) else 0.,
                errore_5ms_mA=1e3*np.abs(e[k0+40:]).max(), id_max_A=np.abs(I[:, 0]).max(),
                umax_V=np.hypot(*U.T).max(), J=J)
casi = {"meta In, fermo": (m, 0, .5), "In, 3000 rpm": (m, we, 1.),
        "In, 3000 rpm, impianto reale": (m.variato(kL=KL_REALE), we, 1.)}
fig, ax = plt.subplots(2, 3, figsize=(14, 6.5), sharex=True); out = {}
for j, (n, (mv, w, a)) in enumerate(casi.items()):
    N = 168; r = np.zeros((N, 2)); r[8:, 1] = a*m.In; t = np.arange(N)*.125-1
    ax[0, j].plot(t, r[:, 1], 'k--', lw=1, label="riferimento")
    for nome, c, col in (("PI", PI(m), "#1f77b4"), ("LQR", LQRv(m, rho), "#d95f02")):
        I, U = simula(c, r, mv, w); M = metriche(I, U, r); out[f"{n} | {nome}"] = {k: float(v) for k, v in M.items()}
        print(f"{n:30s}{nome:4s}", "  ".join(f"{k}={v:.2f}" for k, v in M.items()))
        ax[0, j].plot(t, I[:, 1], color=col, label=f"iq {nome}"); ax[1, j].plot(t, I[:, 0], color=col, label=f"id {nome}")
    ax[0, j].set_title(n); ax[1, j].set_xlabel("ms")
    for a_ in ax[:, j]: a_.grid(alpha=.3); a_.legend(fontsize=8); a_.set_xlim(-1, 5)
ax[0, 0].set_ylabel("iq [A]"); ax[1, 0].set_ylabel("id [A]"); fig.tight_layout(); fig.savefig("risultati/base_pi_lqr.png", dpi=110)
json.dump(dict(rho=rho, kL_reale=KL_REALE, Kp_PI=PI(m).Kp, Ki_PI=PI(m).Ki, casi=out), open("risultati/base.json", "w"), indent=1)
