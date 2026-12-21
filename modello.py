"""Anello di corrente di un PMSM isotropo in dq, passo 125 us.

Ritardo: u calcolata al ciclo k e' applicata nel ciclo k+1 (1 Ts), il
mantenitore di ordine zero aggiunge circa mezzo campione: totale 1.5 Ts.
Correnti e tensioni in valore di picco (trasformazione ad ampiezza costante).
"""
from dataclasses import dataclass, replace
import numpy as np
from scipy.linalg import expm

TS = 125e-6
VDC = 220*np.sqrt(2)
UMAX = VDC/np.sqrt(3)


@dataclass(frozen=True)
class Motore:
    Rs: float = 0.7323      # ohm
    L: float = 2.785e-3     # H, Ld = Lq
    psi: float = np.sqrt(2)*0.46/(3*5)   # Wb, da Kt = 0.46 Nm/Arms
    p: int = 5
    In: float = 5.1*np.sqrt(2)           # A di picco
    wm_nom: float = 3000*2*np.pi/60

    @property
    def we_nom(self):
        return self.p*self.wm_nom

    def variato(self, kR=1., kL=1., kpsi=1.):
        return replace(self, Rs=self.Rs*kR, L=self.L*kL, psi=self.psi*kpsi)


def discreto(m, we, Ts=TS):
    """i(k+1) = A i + B u + E, con E effetto della fcem (esatto, ZOH)."""
    Ac = np.array([[-m.Rs/m.L, we], [-we, -m.Rs/m.L]])
    M = np.zeros((5, 5))
    M[:2, :2] = Ac
    M[:2, 2:4] = np.eye(2)/m.L
    M[1, 4] = -we*m.psi/m.L
    P = expm(M*Ts)
    return P[:2, :2], P[:2, 2:4], P[:2, 4]


def satura(u, umax=UMAX):
    n = np.hypot(*u)
    return u if n <= umax else u*(umax/n)


def simula(ctrl, rif, m, we, umax=UMAX, rumore=0., seed=0):
    """rif: matrice N x 2 dei riferimenti (id, iq). Restituisce i, u calcolate."""
    A, B, E = discreto(m, we)
    rng = np.random.default_rng(seed)
    N = len(rif)
    I = np.zeros((N, 2)); U = np.zeros((N, 2))
    i = np.zeros(2)
    u_app = np.array([0., we*m.psi])      # parte a corrente nulla in equilibrio
    ctrl.reset(we, u_app)
    for k in range(N):
        I[k] = i
        u = satura(ctrl.passo(i + rumore*rng.standard_normal(2), rif[k]), umax)
        ctrl.applicata(u)
        U[k] = u
        i = A@i + B@u_app + E
        u_app = u
    return I, U
