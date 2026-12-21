"""TD3 (Fujimoto et al., 2018) essenziale, in PyTorch, su CPU.
Iperparametri quelli dell'articolo originale, salvo dove indicato."""
import copy, os, numpy as np, torch, torch.nn as nn, torch.nn.functional as F


def rete(i, o, h=256, uscita=None):
    s = [nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o)]
    return nn.Sequential(*(s + ([uscita] if uscita else [])))


class Critico(nn.Module):
    def __init__(self, no, na, base=None):
        super().__init__(); self.q1 = rete(no+na, 1); self.q2 = rete(no+na, 1); self.base = base
        if base is not None:                 # la rete impara solo la differenza dal valore LQR
            with torch.no_grad():
                for q in (self.q1, self.q2): q[-1].weight.mul_(1e-3); q[-1].bias.zero_()

    def forward(self, s, a):
        x = torch.cat([s, a], 1); q1, q2 = self.q1(x), self.q2(x)
        if self.base is not None:
            b = self.base(s, a); q1, q2 = q1 + b, q2 + b
        return q1, q2


class Memoria:
    def __init__(self, no, na, n=1_000_000):
        self.s = np.zeros((n, no), np.float32); self.a = np.zeros((n, na), np.float32)
        self.r = np.zeros((n, 1), np.float32); self.s2 = np.zeros((n, no), np.float32)
        self.d = np.zeros((n, 1), np.float32); self.n, self.k, self.pieno = n, 0, 0

    def metti(self, s, a, r, s2, d):
        j = self.k; self.s[j], self.a[j], self.r[j], self.s2[j], self.d[j] = s, a, r, s2, d
        self.k = (j+1) % self.n; self.pieno = min(self.pieno+1, self.n)

    def estrai(self, b, rng):
        j = rng.integers(0, self.pieno, b)
        return [torch.from_numpy(x[j]) for x in (self.s, self.a, self.r, self.s2, self.d)]


class TD3:
    def __init__(self, no, na, gamma=.99, tau=.005, lr=float(os.environ.get("LR", "3e-4")), rumore_pol=.2, clip=.5, ritardo=2, base=None):
        self.attore = rete(no, na, h=int(os.environ.get("HID_ATT", "256")), uscita=nn.Tanh())   # HID_ATT: attore piu piccolo per l embedded (15/12)
        with torch.no_grad():            # partenza neutra: azione ~0 (PI puro / tensione ferma)
            self.attore[-2].weight.mul_(1e-3); self.attore[-2].bias.zero_()
        self.attore_t = copy.deepcopy(self.attore)
        self.critico = Critico(no, na, base); self.critico_t = copy.deepcopy(self.critico)
        self.oa = torch.optim.Adam(self.attore.parameters(), lr); self.oc = torch.optim.Adam(self.critico.parameters(), lr)
        self.g, self.tau, self.rp, self.clip, self.rit, self.it = gamma, tau, rumore_pol, clip, ritardo, 0

    @torch.no_grad()
    def agisci(self, s):
        return self.attore(torch.as_tensor(s).unsqueeze(0))[0].numpy()

    def impara(self, mem, b, rng):
        s, a, r, s2, d = mem.estrai(b, rng); self.it += 1
        with torch.no_grad():
            rum = (torch.randn_like(a)*self.rp).clamp(-self.clip, self.clip)
            a2 = (self.attore_t(s2) + rum).clamp(-1, 1)
            q1, q2 = self.critico_t(s2, a2); y = r + self.g*(1-d)*torch.min(q1, q2)
        c1, c2 = self.critico(s, a); lc = F.mse_loss(c1, y) + F.mse_loss(c2, y)
        self.oc.zero_grad(); lc.backward(); self.oc.step()
        if self.it % self.rit == 0:
            la = -self.critico(s, self.attore(s))[0].mean()
            self.oa.zero_grad(); la.backward(); self.oa.step()
            for n, t in ((self.attore, self.attore_t), (self.critico, self.critico_t)):
                for p, pt in zip(n.parameters(), t.parameters()): pt.data.mul_(1-self.tau).add_(self.tau*p.data)
        return lc.item()
