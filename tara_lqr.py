"""Taratura del peso LQR rho (forma incrementale, qd = 0) sulle specifiche concordate (15/12):
sovraelongazione <= 5%, assestamento al 2% entro 1 ms, errore a regime nullo
(|e| < 0,1% In dopo 5 ms). Scenari nominali: meta' In da fermo, In a 3000 rpm.
Fra i rho che rispettano le specifiche si sceglie il piu' alto (meno sforzo
di tensione, risposta piu' tranquilla). Questi pesi sono anche
quelli della ricompensa dell'agente."""
import json, numpy as np
from modello import TS, Motore, simula
from controllori import LQRv

m = Motore(); N = 160 + 8   # 20 ms dopo il gradino


def prova(rho, qd=0.):
    peg = 0; ris = {}
    for nome, w, a in (("fermo", 0., .5), ("3000rpm", m.we_nom, 1.)):
        r = np.zeros((N, 2)); r[8:, 1] = a*m.In
        I, U = simula(LQRv(m, rho, qd), r, m, w)
        q = I[8:, 1]/(a*m.In); fuori = np.where(np.abs(q-1) > .02)[0]
        sov = 100*(q.max()-1); ass = (fuori[-1]+1)*TS*1e3 if len(fuori) else 0
        reg = np.abs(r[8+40:, :] - I[8+40:, :]).max()/m.In*100
        ris[nome] = dict(sovra_pc=sov, assest_ms=ass, errore_dopo_5ms_pc=reg)
        peg = max(peg, sov/5, ass/1, reg/.1)
    return peg, ris


if __name__ == "__main__":
    righe = [(rho, *prova(rho)) for rho in np.geomspace(1e-3, 1e3, 121)]
    ok = [x for x in righe if x[1] <= 1]
    print(f"rho provati {len(righe)}, che rispettano le specifiche {len(ok)}: da {ok[0][0]:.3g} a {ok[-1][0]:.3g}")
    rho, peg, ris = ok[-1]
    print(f"scelta: rho={rho:.4g}"); print(json.dumps(ris, indent=1))
    json.dump(dict(rho=rho, qd=0., specifiche="sovra<=5%, assest 2% <=1 ms, |e|<0.1% In dopo 5 ms",
                   esito=ris, rho_ok=[ok[0][0], ok[-1][0]]), open("risultati/pesi_lqr.json", "w"), indent=1)
