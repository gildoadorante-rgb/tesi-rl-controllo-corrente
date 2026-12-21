"""Critico informato dal Riccati (idea 15/12, seconda meta').

Q(s, a) = Q_LQR(s, a) + rete(s, a), con la rete che parte quasi a zero.
Q_LQR e' il valore dell'LQR incrementale scontato (stesso gamma di TD3):
    Q_LQR = -[ s'Qs + du'R du + gamma (Fs + G du)' P_g (Fs + G du) ] - lam |delta|^2/Umax^2
con du = -K s + delta (azione dell'LQR piu' la correzione dell'agente) e
s = [di, dua, e] ricostruito dall'osservazione. F, G, P_g dipendono dalla
velocita': si calcolano su una griglia e si interpolano.
Approssimazioni dichiarate: la correzione non si accumula nell'LQR (delta(k-1)
ignorato), modello nominale, nessuna saturazione: e' proprio quello che la
rete deve imparare.
"""
import numpy as np, torch, torch.nn as nn
from scipy.linalg import solve_discrete_are
from modello import UMAX, Motore
from controllori import aumentato_v, pesi_v
import ambiente as A


class BaseRiccati(nn.Module):
    def __init__(self, gamma, m=None, n=121):
        super().__init__()
        m = m or Motore(); self.m = m
        wg = np.linspace(-A.VEL_MAX, A.VEL_MAX, n)*m.we_nom
        Qe, _, R = pesi_v(m, A.RHO); Q = np.zeros((6, 6)); Q[4:, 4:] = Qe
        Fs, Gs, Ps, Ks = [], [], [], []
        for w in wg:
            F, G = aumentato_v(m, w); g = np.sqrt(gamma)
            P = solve_discrete_are(g*F, g*G, Q, R)
            K = np.linalg.solve(R + G.T@P@G, G.T@P@F)          # LQR dell'agente base (non scontato)
            Fs.append(F); Gs.append(G); Ps.append(P); Ks.append(K)
        t = lambda x: torch.tensor(np.array(x), dtype=torch.float32)
        self.register_buffer("wg", t(wg)); self.register_buffer("F", t(Fs)); self.register_buffer("G", t(Gs))
        self.register_buffer("P", t(Ps)); self.register_buffer("Q", t(Q)); self.register_buffer("R", t(R))
        self.gamma = gamma

    def forward(self, o, a):
        m = self.m
        s = torch.cat([o[:, 0:2]*m.In/10, o[:, 2:4]*UMAX/10, o[:, 4:6]*m.In/A.OBS_E], 1)
        w = o[:, 6]*m.we_nom
        x = (w - self.wg[0])/(self.wg[1] - self.wg[0]); j = x.floor().clamp(0, len(self.wg)-2).long(); f = (x - j).clamp(0, 1)[:, None, None]
        F = self.F[j]*(1-f) + self.F[j+1]*f; G = self.G[j]*(1-f) + self.G[j+1]*f; P = self.P[j]*(1-f) + self.P[j+1]*f
        Gt = G.transpose(1, 2)
        K = torch.linalg.solve(self.R + Gt@P@G, Gt@P@F)
        delta = a*A.DC_MAX
        du = -(K@s[:, :, None])[:, :, 0] + delta
        s2 = (F@s[:, :, None] + G@du[:, :, None])[:, :, 0]
        c = (s*(s@self.Q)).sum(1) + (du*(du@self.R)).sum(1) + self.gamma*(s2[:, None, :]@P@s2[:, :, None])[:, 0, 0]
        c = c + A.LAM*(delta**2).sum(1)/UMAX**2
        return -(c*A.SCALA_R)[:, None]
