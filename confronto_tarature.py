"""PI con due smorzamenti, e LQR alla stessa banda del PI: quanto pesa la taratura."""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from modello import *; from controllori import *
m = Motore(); T = 1.8*TS; qi = .05
def banda(c):
    N = 8192; r = np.zeros((N, 2)); r[:, 1] = .01; I, _ = simula(c, r, m, 0.)
    g = np.abs(np.fft.rfft(np.diff(I[:, 1], prepend=0))/.01); return np.fft.rfftfreq(N, TS)[np.argmax(g < 2**-.5)]
def margine(c):
    w = np.linspace(50, np.pi/TS, 200000); z = np.exp(1j*w*TS); a = np.exp(-m.Rs/m.L*TS); b = (1-a)/m.Rs
    Lp = (c.Kp + c.Ki*TS*z/(z-1))*b/(z-a)/z; k = np.argmax(np.abs(Lp) < 1); return 180+np.degrees(np.angle(Lp[k])), w[k]/2/np.pi
fig, ax = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
for j, (d, n) in enumerate(((.505, "taratura originale (smorz. 0,5)"), (2**-.5, "smorzamento 0,707"))):
    bw = 1/(2*2*np.pi*d*T); p = PI(m, bw); b = banda(p); lo, hi = 1e-4, 1e3
    for _ in range(40):
        c = np.sqrt(lo*hi); lo, hi = (c, hi) if banda(LQR(m, c, qi)) > b else (lo, c)
    rho = np.sqrt(lo*hi); pm, fc = margine(p); print(f"{n}: Kp={p.Kp:.2f} Ki={p.Ki:.0f} taglio {fc:.0f} Hz margine {pm:.0f} gradi, banda {b:.0f} Hz, rho LQR {rho:.3f}")
    N = 400; r = np.zeros((N, 2)); r[8:, 1] = m.In; t = np.arange(N)*.125-1; ax[j].plot(t, r[:, 1], 'k--', lw=1)
    for nm, k in (("PI", p), ("LQR", LQR(m, rho, qi))):
        for lab, mv in (("nominale", m), ("Rs +40%, L -20%", m.variato(1.4, .8))):
            I, U = simula(k, r, mv, m.we_nom); q = I[8:, 1]/m.In; f = np.where(abs(q-1) > .02)[0]
            print(f"   {nm:4s}{lab:17s} sovra {100*(q.max()-1):5.1f}%  assest {(f[-1]+1)*.125:.2f} ms  id max {abs(I[:,0]).max():.2f} A  |u| max {np.hypot(*U.T).max():.0f} V")
            if lab == "nominale": ax[j].plot(t, I[:, 1], label=nm)
    ax[j].set_title(n); ax[j].set_xlim(-.5, 5); ax[j].grid(alpha=.3); ax[j].legend(); ax[j].set_xlabel("ms")
ax[0].set_ylabel("iq [A], In a 3000 rpm"); fig.tight_layout(); fig.savefig("risultati/confronto_tarature.png", dpi=110)
