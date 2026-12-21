"""Ambiente di addestramento per l'agente: stesso impianto di modello.py,
stesso passo (125 us), stesso ritardo, stessa saturazione di tensione.

Due versioni (decisione 15/12):
  "intera"     l'agente comanda la variazione di tensione du, come l'LQR
               incrementale: u(k) = u(k-1) + du(k).
  "correzione" la tensione e' quella del PI piu' una correzione:
               u(k) = u_PI(k) + du_c(k).

Ricompensa a ogni passo = meno il costo di passo dell'LQR (stessi pesi):
  r = -( |e|^2/In^2 + rho |du|^2/Umax^2 )        con du = variazione di u
e nella versione "correzione" in piu'  - lam |du_c|^2/Umax^2.

Osservazione (normalizzata): [di/In*10, dua/Umax*10, e/In, we/we_nom, r/In]
piu', nella versione "correzione", u_PI/Umax. E' lo stato dell'LQR
incrementale piu' le grandezze da cui dipende il punto di lavoro.

Episodio: 20 ms (160 passi). Si parte in equilibrio con un riferimento r0
e si applica un gradino a r1; velocita' (fino a +-6000 rpm) e riferimenti
estratti a caso.
"""
import json, os
import numpy as np
from modello import TS, UMAX, Motore, discreto, satura
from controllori import PI, LQRv

RHO = json.load(open(os.path.join(os.path.dirname(__file__), "risultati", "pesi_lqr.json")))["rho"]
DU_MAX = 90.     # V per passo, 1,5 volte il massimo usato dall'LQR
DC_MAX = 20.     # V, correzione massima sopra il PI (60 nella prima prova)
LAM = 0.1        # peso della correzione (versione "correzione")
PASSI = 160
COSTO_MAX = float(os.environ.get("COSTO_MAX", "inf"))   # taglio del costo di passo (prove 15/12)
LIM_DIV = float(os.environ.get("LIM_DIV", "4"))           # chiusura episodio oltre LIM_DIV*In
PEN_DIV = float(os.environ.get("PEN_DIV", "100"))
OBS_E = float(os.environ.get("OBS_E", "1"))   # guadagno sull'errore nell'osservazione
SCALA_R = float(os.environ.get("SCALA_R", "1"))
VEL_MAX = 2.     # velocita' massima di addestramento: 6000 rpm (2 volte i 3000 di motor_par.m)


def u_equilibrio(A, B, E, i):
    return np.linalg.solve(B, (np.eye(2) - A)@i - E)


class Osservatore:
    """Costruisce osservazione e tensione dall'azione; usato sia
    dall'ambiente sia dal controllore che fa girare l'agente addestrato."""
    def __init__(self, m, versione):
        self.m, self.v = m, versione
        self.n_obs = 9 if versione == "intera" else 11   # "correzione", "residuo_lqr": +u_base

    def reset(self, we, i0, u0):
        self.we = we; self.ip = np.array(i0, float); self.u = np.array(u0, float); self.dua = np.zeros(2)
        if self.v == "correzione":
            self.pi = PI(self.m); self.pi.reset(we, u0)
            self.pi.e = np.zeros(2)
            self.pi.ff = np.array([-we*self.m.L*i0[1], we*self.m.L*i0[0] + we*self.m.psi])
            self.pi.I = np.array(u0) - self.pi.ff           # integrale in equilibrio
        if self.v == "residuo_lqr":                         # idea 15/12: correzione sopra l'LQR
            self.lqr = LQRv(self.m, RHO); self.lqr.reset(we, u0); self.lqr.ip = np.array(i0, float)

    def osserva(self, i, r):
        m = self.m; di = i - self.ip; self.ip = i.copy(); self.i, self.r = i, r
        o = [di/m.In*10, self.dua/UMAX*10, (i - r)/m.In*OBS_E, [self.we/m.we_nom], r/m.In]
        if self.v == "correzione":
            self.upi = self.pi.passo(i, r); o.append(self.upi/UMAX)
        if self.v == "residuo_lqr":
            self.upi = self.lqr.passo(i, r); o.append(self.upi/UMAX)
        return np.concatenate(o).astype(np.float32)

    def tensione(self, a):
        a = np.clip(a, -1, 1)
        if self.v == "intera":
            self.dc = np.zeros(2); return self.u + a*DU_MAX
        self.dc = a*DC_MAX; return self.upi + self.dc

    def applicata(self, u):
        if self.v == "correzione": self.pi.applicata(u)
        if self.v == "residuo_lqr": self.lqr.applicata(satura(self.upi))   # l'LQR resta se stesso, la correzione non si accumula
        self.dua = u - self.u; self.u = u

    def costo(self):
        e = self.i - self.r
        c = e@e/self.m.In**2 + RHO*self.dua@self.dua/UMAX**2
        return c + LAM*self.dc@self.dc/UMAX**2


class Ambiente:
    def __init__(self, versione="intera", m=None, seed=0, kL=(1., 1.), vero=False):
        """kL: intervallo da cui estrarre a ogni episodio il fattore
        sull'induttanza dell'impianto (domain randomization, 15/12); il
        controllore e l'osservazione restano sul modello nominale."""
        self.m = m or Motore(); self.oss = Osservatore(self.m, versione); self.kL = kL
        self.vero = vero    # True: ricompensa senza taglio ne' scala (valutazione)
        self.n_obs, self.n_act = self.oss.n_obs, 2
        self.rng = np.random.default_rng(seed)

    def reset(self, we=None, r0=None, r1=None, kL=None):
        m, g = self.m, self.rng
        self.we = g.uniform(-1, 1)*VEL_MAX*m.we_nom if we is None else we
        self.r0 = np.array([0., g.uniform(-1, 1)*m.In]) if r0 is None else np.array(r0, float)
        self.r1 = np.array([0., g.uniform(-1, 1)*m.In]) if r1 is None else np.array(r1, float)
        self.kl = g.uniform(*self.kL) if kL is None else kL
        self.A, self.B, self.E = discreto(m.variato(kL=self.kl), self.we)
        self.i = self.r0.copy(); u0 = u_equilibrio(self.A, self.B, self.E, self.i)
        self.u_app = u0; self.k = 0
        self.oss.reset(self.we, self.i, u0)
        return self.oss.osserva(self.i, self.r1)

    def step(self, a):
        u = satura(self.oss.tensione(a)); self.oss.applicata(u)
        c = self.oss.costo()
        rew = -c if self.vero else -min(c, COSTO_MAX)*SCALA_R
        self.i = self.A@self.i + self.B@self.u_app + self.E; self.u_app = u
        self.k += 1; fine = self.k >= PASSI
        if np.abs(self.i).max() > LIM_DIV*self.m.In:      # divergenza: si chiude con penalita'
            # in valutazione (vero): i passi mancanti pagano la corrente al limite, altrimenti
            # divergere presto costerebbe meno che controllare bene (errore trovato 15/12)
            pen = LIM_DIV**2*(PASSI - self.k) if self.vero else PEN_DIV*SCALA_R
            return self.oss.osserva(self.i, self.r1), rew - pen, True, True
        return self.oss.osserva(self.i, self.r1), float(rew), fine, False


class ControlloreAgente:
    """Fa girare una politica addestrata dentro modello.simula, come PI e LQR."""
    def __init__(self, politica, m, versione):
        self.pol = politica; self.oss = Osservatore(m, versione); self.m = m

    def reset(self, we, u0):
        self.oss.reset(we, np.zeros(2), u0)

    def passo(self, i, r):
        return self.oss.tensione(self.pol(self.oss.osserva(i, r)))

    def applicata(self, u):
        self.oss.applicata(u)
