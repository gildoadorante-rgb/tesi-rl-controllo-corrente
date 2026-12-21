"""Addestramento TD3: python addestra.py <intera|correzione> <seed> <passi> [rand].
"rand": induttanza dell'impianto estratta a ogni episodio fra 1 e 1,6 volte la nominale.
Salva la politica in risultati/agenti/ e la curva di apprendimento.
Valutazione periodica: ritorno medio su 10 episodi fissi (stessi per tutti)
e, come riferimento, il ritorno dell'LQR (intera) o del PI (correzione)."""
import sys, time, json, os, numpy as np, torch
from ambiente import Ambiente, PASSI, RHO, DU_MAX, VEL_MAX
from controllori import LQRv
from td3 import TD3, Memoria

ver, seed, tot = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
ESPL = os.environ.get("ESPL", "uniforme")   # fase iniziale: azioni uniformi o politica neutra + rumore
RUM = float(os.environ.get("RUM", ".05")); GAMMA = float(os.environ.get("GAMMA", ".99")); NOME = os.environ.get("NOME", "")
rand = len(sys.argv) > 4 and sys.argv[4] == "rand"; tag = ver + ("_rand" if rand else "") + NOME
torch.manual_seed(seed); torch.set_num_threads(2); rng = np.random.default_rng(seed)
env = Ambiente(ver, seed=seed, kL=(1., 1.6) if rand else (1., 1.)); RICCATI = os.environ.get("RICCATI") == "1"      # critico informato dal Riccati (solo residuo_lqr)
if RICCATI:
    from critico_riccati import BaseRiccati
ag = TD3(env.n_obs, 2, gamma=GAMMA, base=BaseRiccati(GAMMA) if RICCATI else None); mem = Memoria(env.n_obs, 2)
VAL = [dict(we=w, r0=[0, a], r1=[0, b]) for w, a, b in np.random.default_rng(12345).uniform(-1, 1, (10, 3))*[VEL_MAX*env.m.we_nom, env.m.In, env.m.In]]


KL_REALE = 1.4


def valuta(pol, kL=1., v=None):
    e = Ambiente(v or ver, vero=True); R = []
    for c in VAL:
        o = e.reset(**c, kL=kL); t = 0; f = False
        while not f:
            o, r, f, _ = e.step(pol(o) if pol else np.zeros(2)); t += r
        R.append(t)
    return float(np.mean(R))


def rif_lqr(kL=1.):
    e = Ambiente("intera", vero=True); R = []
    for c in VAL:
        e.reset(**c, kL=kL); l = LQRv(e.m, RHO); l.reset(e.we, e.u_app); t = 0; f = False
        while not f:
            u = l.passo(e.i, e.r1); _, r, f, _ = e.step((u - e.oss.u)/DU_MAX); l.applicata(e.oss.u); t += r
        R.append(t)
    return float(np.mean(R))


rif = {"LQR": rif_lqr(), "PI": valuta(None, v="correzione"),
       "LQR_reale": rif_lqr(KL_REALE), "PI_reale": valuta(None, KL_REALE, v="correzione")}
print("riferimenti", rif, flush=True)
os.makedirs("risultati/agenti", exist_ok=True); migliore = -np.inf
curva = []; o = env.reset(); t0 = time.time(); AVVIO = 5000
for k in range(1, tot+1):
    a = rng.uniform(-1, 1, 2) if (k < AVVIO and ESPL == "uniforme") else np.clip(ag.agisci(o) + RUM*rng.standard_normal(2), -1, 1)
    o2, r, fine, div = env.step(a); mem.metti(o, a, r, o2, float(div)); o = env.reset() if fine else o2
    if k >= AVVIO: ag.impara(mem, 256, rng)
    if k % 5000 == 0:
        v = valuta(ag.agisci); vr = valuta(ag.agisci, KL_REALE); curva.append((k, v, vr))
        crit = (v + vr)/2 if rand else v      # con impianto casuale conta anche il reale
        if crit > migliore:      # si tiene la politica migliore sugli episodi di valutazione
            migliore = crit; torch.save(ag.attore.state_dict(), f"risultati/agenti/td3_{tag}_s{seed}.pt")
        print(f"{ver} seed {seed} passo {k} ritorno {v:.3f} reale {vr:.3f}  ({time.time()-t0:.0f} s)", flush=True)
json.dump(dict(versione=ver, rand=rand, seed=seed, passi=tot, riferimenti=rif, migliore=migliore, curva=curva,
               config={k: os.environ.get(k) for k in ("ESPL", "RUM", "GAMMA", "LR", "OBS_E", "SCALA_R", "COSTO_MAX", "PEN_DIV", "LIM_DIV", "RICCATI", "HID_ATT")}),
          open(f"risultati/agenti/td3_{tag}_s{seed}.json", "w"), indent=1)
