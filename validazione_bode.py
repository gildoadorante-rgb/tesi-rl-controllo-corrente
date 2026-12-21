"""Bode dell'anello di corrente: sweep misurati sul motore reale a banda
500/600/700 Hz (misure/bode/
AnelloCorrente*HzBDW*.OSC, traccia a 250 us) contro il modello con lo stesso
PI (Kp = L*1.8Ts*wn^2, Ti = L/R) alimentato con lo stesso riferimento."""
import glob, json, re
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from modello import TS, Motore, simula
from controllori import PI

DIR = "misure/bode/"  # misure al banco, non incluse nel repository
m = Motore()


def frf(x, y, dt):
    X, Y = np.fft.rfft(x), np.fft.rfft(y)
    f = np.fft.rfftfreq(len(x), dt)
    ok = np.abs(X) > 0.05*np.abs(X).max()
    return f[ok], Y[ok]/X[ok]


def liscia(f, H, bande=np.geomspace(20, 1900, 60)):
    fc, Hc = [], []
    for a, b in zip(bande[:-1], bande[1:]):
        s = (f >= a) & (f < b)
        if s.any():
            fc.append(np.sqrt(a*b)); Hc.append(np.mean(H[s]))
    return np.array(fc), np.array(Hc)


fig, (a1, a2) = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
out = {}
col = {500: "C0", 600: "C1", 700: "C3"}
for bw in (500, 600, 700):
    picchi_mis, picchi_mod = [], []
    for k, nome in enumerate(sorted(glob.glob(DIR + f"AnelloCorrente{bw}HzBDW*.OSC"))):
        d = np.loadtxt(nome); dt = (d[1, 0] - d[0, 0])*1e-3
        r, y = d[:, 1], d[:, 2]
        f, H = liscia(*frf(r, y, dt))
        # modello: stesso riferimento, ricampionato a 125 us
        n = int(round(dt/TS)); rif = np.zeros((len(r)*n, 2)); rif[:, 1] = np.repeat(r, n)
        I, _ = simula(PI(m, bw=bw), rif, m, 0.)
        fm, Hm = liscia(*frf(r, I[::n, 1], dt))
        picchi_mis.append(20*np.log10(np.abs(H).max())); picchi_mod.append(20*np.log10(np.abs(Hm).max()))
        if k == 0:
            a1.semilogx(f, 20*np.log10(np.abs(H)), "o", ms=3, color=col[bw], label=f"misura {bw} Hz")
            a1.semilogx(fm, 20*np.log10(np.abs(Hm)), "-", color=col[bw], label=f"modello {bw} Hz")
            a2.semilogx(f, np.degrees(np.unwrap(np.angle(H))), "o", ms=3, color=col[bw])
            a2.semilogx(fm, np.degrees(np.unwrap(np.angle(Hm))), "-", color=col[bw])
            fb = lambda ff, HH: float(ff[np.argmax(20*np.log10(np.abs(HH)) < -3)]) if (20*np.log10(np.abs(HH)) < -3).any() else None
            out[bw] = dict(banda_misura_Hz=fb(f, H), banda_modello_Hz=fb(fm, Hm))
    out[bw] |= dict(picco_misura_dB=[round(p, 1) for p in picchi_mis], picco_modello_dB=round(np.mean(picchi_mod), 1))
a1.set_ylabel("modulo [dB]"); a1.grid(True, which="both"); a1.legend(fontsize=7, ncol=3)
a1.set_title("Anello di corrente: Bode misurato contro modello, tre bande")
a2.set_ylabel("fase [gradi]"); a2.set_xlabel("frequenza [Hz]"); a2.grid(True, which="both")
fig.tight_layout(); fig.savefig("risultati/validazione_bode.png", dpi=130)
json.dump(out, open("risultati/validazione_bode.json", "w"), indent=1)
print(json.dumps(out, indent=1))
