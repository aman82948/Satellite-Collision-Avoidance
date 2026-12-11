"""Quantum part (syllabus Theme D): Grover's search for the cheapest safe burn among 16 fixed burns.

16 burns = 4 burn times (15, 25, 35, 45 min before the closest approach) x 4 directions (forward, backward, up, down)
-> 4 qubits |b3 b2 b1 b0>:  b3 b2 = burn time,  b1 b0 = direction.   Example |1100> = 45 min before, forward.

Gates are built as our own matrices:  H (Hadamard), X (Pauli-X), MCZ (multi-controlled Z: -1 on |1111>).
  start      |s> = H(x)4 |0000>                         every burn has probability 1/16
  oracle     O|k> = -|k> if burn k is safe, else |k>     (built from X and MCZ)
  diffusion  D = H(x)4 X(x)4 MCZ X(x)4 H(x)4             reflects every amplitude about the mean
  one Grover step = D O.  With M safe burns, sin(theta) = sqrt(M/16) and P(safe) after r steps = sin^2((2r+1) theta)
Cheapest safe burn: repeat the search with a tighter oracle (cost below the best found so far) until nothing is marked
(Durr and Hoyer, 1996).
Honest limit: the oracle needs each burn's miss distance, which we compute classically first, so this shows the
algorithm on our problem; it is not a speed-up.

Run on its own:  python quantum.py      (uses the default CDM event)
"""
import numpy as np
import orbit_math as om

LEADS = [15, 25, 35, 45]
DIRS = ["forward", "backward", "up", "down"]
N = 16

H1 = np.array([[1, 1], [1, -1]]) / np.sqrt(2); X1 = np.array([[0, 1], [1, 0]])
def kron4(m): return np.kron(np.kron(m, m), np.kron(m, m))
H, X = kron4(H1), kron4(X1)
MCZ = np.eye(N); MCZ[15, 15] = -1
DIFF = H @ X @ MCZ @ X @ H                      # = -(2|s><s| - I): same probabilities as the textbook form


def oracle(marked):
    """Phase oracle from X and MCZ: for each marked k, X gates map |k> to |1111>, MCZ flips the sign, X maps back."""
    O = np.eye(N)
    for k in marked:
        flip = [1 - int(b) for b in format(k, "04b")]           # X on every qubit that is 0 in k
        Xk = np.eye(1)
        for f in flip: Xk = np.kron(Xk, X1 if f else np.eye(2))
        O = Xk @ MCZ @ Xk @ O
    return O


def start():
    s = np.zeros(N); s[0] = 1
    return H @ s


def best_steps(M):
    if M == 0 or M == N: return 0
    th = np.arcsin(np.sqrt(M / N)); return max(1, int(round(np.pi / (4 * th) - .5)))


def candidates(sc, ca, d_safe, dv_max):
    """Classical part: size and check of each of the 16 fixed burns. Along direction u the linear model gives
    the size s = (d_safe - m0) / (g.u); usable only if g.u > 0. Each burn is then checked by full re-propagation."""
    out = []
    for li, lead in enumerate(LEADS):
        ib, k, A, g, m0 = om.linear_model(sc, ca, lead * 60)
        r, v = sc["Rs"][ib], sc["Vs"][ib]
        rh = r / np.linalg.norm(r); nh = np.cross(r, v); nh /= np.linalg.norm(nh); th = np.cross(nh, rh)
        for di, u in enumerate([th, -th, rh, -rh]):
            gu = float(g @ u); c = dict(k=4 * li + di, lead=lead, dir=DIRS[di], ib=ib, dv=None, miss=None, safe=False)
            if gu > 1e-9:
                s = max(d_safe - m0, 0) / gu
                for _ in range(6):                               # re-scale until the full path lands just outside d_safe
                    if s > dv_max * 1.5: break
                    Rn, Vn, _ = om.burn(sc, ib, s * u); miss = om.closest_approach(sc["t"], Rn, Vn, sc["Rd"], sc["Vd"])["miss"]
                    if d_safe - 1e-6 <= miss <= 1.1 * d_safe: break                # close enough above the safe distance
                    s *= 1.01 * (d_safe - m0) / max(miss - m0, 1e-3)    # rescale: the miss grows about linearly with s
                c.update(dv=float(s), miss=float(miss) if s <= dv_max * 1.5 else None, u=u)
                c["safe"] = c["miss"] is not None and c["miss"] >= d_safe - 1e-6 and s <= dv_max
            out.append(c)
    return out


def probs(state): return np.round(np.abs(state) ** 2, 6)


def run_steps(marked):
    """States the interface shows: start, after the oracle, after each Grover step."""
    s0 = start(); O = oracle(marked); r = best_steps(len(marked))
    after_oracle = O @ s0; st = s0.copy()
    for _ in range(r): st = DIFF @ (O @ st)
    M = len(marked); th = float(np.arcsin(np.sqrt(M / N))) if M else 0.0
    return dict(start=probs(s0).tolist(), oracle=probs(after_oracle).tolist(), signs=np.sign(after_oracle).tolist(),
                final=probs(st).tolist(), steps=r, M=M, theta=th, p_safe=float(sum(probs(st)[k] for k in marked)),
                p_formula=float(np.sin((2 * r + 1) * th) ** 2) if M else 0.0)


def cheapest(cands, rng):
    """Durr-Hoyer minimum search: keep tightening the oracle until no cheaper safe burn is left."""
    safe = [c for c in cands if c["safe"]]
    if not safe: return [], None
    best = rng.choice(safe); rounds = []
    while True:
        marked = [c["k"] for c in safe if c["dv"] < best["dv"] - 1e-12]
        if not marked:
            rounds.append(dict(limit=best["dv"], marked=[], got=None, p=0.0)); break
        st = start(); O = oracle(marked)
        for _ in range(best_steps(len(marked))): st = DIFF @ (O @ st)
        p = probs(st); p = p / p.sum(); k = int(rng.choice(N, p=p))
        rounds.append(dict(limit=best["dv"], marked=marked, got=k, p=float(sum(p[m] for m in marked))))
        if k in marked: best = cands[k]
    return rounds, best


if __name__ == "__main__":
    import omm_data, satcat_data, cdm_data
    cat = satcat_data.add_type_and_country(omm_data.load_omm()[0], satcat_data.load_satcat())
    ev = cdm_data.usable_events(cdm_data.load_cdm()[0], cat); x = ev[ev.SAT_1_NAME.str.startswith("COSMOS 1011") | ev.SAT_2_NAME.str.startswith("COSMOS 1011")].iloc[0]
    pid, qid = (x.SAT_1_ID, x.SAT_2_ID) if x.SAT1_OBJECT_TYPE == "PAYLOAD" else (x.SAT_2_ID, x.SAT_1_ID)
    sc = om.encounter(cat.loc[pid], cat.loc[qid], x.TCA); ca = om.closest_approach(sc["t"], sc["Rs"], sc["Vs"], sc["Rd"], sc["Vd"])
    c = candidates(sc, ca, om.CFG["d_safe"], om.CFG["dv_max"]); marked = [q["k"] for q in c if q["safe"]]
    for q in c:
        print(f"|{q['k']:04b}>  {q['lead']} min  {q['dir']:<8}  " + ("wrong way" if q["dv"] is None else f"{q['dv']:.3f} m/s  miss {q['miss'] or 0:.2f} km") + ("  SAFE" if q["safe"] else ""))
    s = run_steps(marked); print(f"\nsafe burns M = {s['M']}, Grover steps = {s['steps']}, P(safe) = {s['p_safe']:.4f}, formula = {s['p_formula']:.4f}")
    rounds, best = cheapest(c, np.random.default_rng(0))
    print(f"cheapest safe burn: |{best['k']:04b}> {best['lead']} min {best['dir']} {best['dv']:.3f} m/s after {len(rounds)} rounds")
