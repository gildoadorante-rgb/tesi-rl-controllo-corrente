import numpy as np
from scipy.linalg import solve_discrete_are
from modello import TS, UMAX, Motore, discreto


SMORZ = 2**-.5          # smorzamento del PI deciso il 15/12
BW_PI = 1/(2*2*np.pi*SMORZ*1.8*TS)   # circa 500 Hz, Kp 6,19


class PI:
    """PI per asse con compensazione di accoppiamento e fcem, antiwindup.
    Taratura: Kp = L*(2*pi*bw)^2*1.8Ts, Ti = L/Rs."""
    def __init__(self, m: Motore, bw=BW_PI):
        T = 1.8*TS
        self.m = m
        self.Kp = m.L*(2*np.pi*bw)**2*T
        self.Ki = self.Kp*m.Rs/m.L

    def reset(self, we, u0):
        self.we = we; self.I = np.zeros(2)

    def passo(self, i, r):
        m = self.m; self.e = r - i
        self.ff = np.array([-self.we*m.L*i[1], self.we*m.L*i[0] + self.we*m.psi])
        return self.Kp*self.e + self.I + self.Ki*TS*self.e + self.ff

    def applicata(self, u):
        # integrale ricalcolato dalla tensione realmente concessa
        self.I = u - self.ff - self.Kp*self.e


def pesi(m, rho, qi):
    """Grandezze normalizzate: errore su In, variazione di tensione su Umax."""
    return np.eye(2)/m.In**2, np.eye(2)*qi/m.In**2, np.eye(2)*rho/UMAX**2


def aumentato(m, we):
    """z = [i, u in attesa, xi], ingresso du. xi = somma(i - r) Ts/tau."""
    A, B, _ = discreto(m, we); tau = m.L/m.Rs
    F = np.zeros((6, 6)); G = np.zeros((6, 2))
    F[:2, :2] = A; F[:2, 2:4] = B; F[2:4, 2:4] = np.eye(2)
    F[4:, :2] = np.eye(2)*TS/tau; F[4:, 4:] = np.eye(2)
    G[2:4] = np.eye(2)
    return F, G


def guadagno_lqr(m, we, rho, qi):
    F, G = aumentato(m, we); Qe, Qi, R = pesi(m, rho, qi)
    Q = np.zeros((6, 6)); Q[:2, :2] = Qe; Q[4:, 4:] = Qi
    P = solve_discrete_are(F, G, Q, R)
    return np.linalg.solve(R + G.T@P@G, G.T@P@F), P, (F, G, Q, R)


class LQR:
    def __init__(self, m, rho, qi):
        self.m, self.rho, self.qi = m, rho, qi

    def reset(self, we, u0):
        self.K, _, _ = guadagno_lqr(self.m, we, self.rho, self.qi)
        self.A, self.B, self.E = discreto(self.m, we)
        self.u = np.array(u0, float); self.xi = np.zeros(2)

    def passo(self, i, r):
        uss = np.linalg.solve(self.B, (np.eye(2) - self.A)@r - self.E)
        self.e = i - r
        z = np.concatenate([self.e, self.u - uss, self.xi])
        self.u_lib = self.u - self.K@z
        return self.u_lib

    def applicata(self, u):
        if np.allclose(u, self.u_lib):      # integra solo fuori saturazione
            self.xi = self.xi + self.e*TS*self.m.Rs/self.m.L
        self.u = u


# ---- LQR in forma incrementale (15/12) -----------------------------------
# stato s = [di(k), dua(k), e(k)]: di = i(k)-i(k-1), dua = variazione della
# tensione in attesa di essere applicata, e = i - r; ingresso du(k).
# L'azione integrale c'e' per costruzione (u = somma dei du), i disturbi
# costanti (fcem) spariscono, e il costo ha solo errore e variazione di
# tensione: lo stesso costo e' la ricompensa dell'agente.

def pesi_v(m, rho, qd=0.):
    return np.eye(2)/m.In**2, np.eye(2)*qd/m.In**2, np.eye(2)*rho/UMAX**2


def aumentato_v(m, we):
    A, B, _ = discreto(m, we)
    F = np.zeros((6, 6)); G = np.zeros((6, 2))
    F[:2, :2] = A; F[:2, 2:4] = B
    F[4:, :2] = A; F[4:, 2:4] = B; F[4:, 4:] = np.eye(2)
    G[2:4] = np.eye(2)
    return F, G


def guadagno_lqr_v(m, we, rho, qd=0.):
    F, G = aumentato_v(m, we); Qe, Qd, R = pesi_v(m, rho, qd)
    Q = np.zeros((6, 6)); Q[:2, :2] = Qd; Q[4:, 4:] = Qe
    P = solve_discrete_are(F, G, Q, R)
    return np.linalg.solve(R + G.T@P@G, G.T@P@F), P, (F, G, Q, R)


class LQRv:
    def __init__(self, m, rho, qd=0.):
        self.m, self.rho, self.qd = m, rho, qd

    def reset(self, we, u0):
        self.K, _, _ = guadagno_lqr_v(self.m, we, self.rho, self.qd)
        self.u = np.array(u0, float); self.dua = np.zeros(2); self.ip = None

    def passo(self, i, r):
        di = np.zeros(2) if self.ip is None else i - self.ip
        self.ip = i.copy()
        s = np.concatenate([di, self.dua, i - r])
        self.u_lib = self.u - self.K@s
        return self.u_lib

    def applicata(self, u):
        self.dua = u - self.u     # variazione davvero concessa (antiwindup naturale)
        self.u = u
