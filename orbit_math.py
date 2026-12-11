"""The mathematics of the project.   Units: km, s, km/s (burn size in m/s).

1  Encounter      SGP4 paths of both objects on a 2 s grid (from omm_data)
2  Closest approach   gradient descent on f(t) = |d(t)|^2,  d = r_sat - r_debris
3  Collision probability   covariance matrices + 2-D Gaussian integrated over the collision disc
4  Smallest burn  convex QP  min |dv|^2  s.t.  g.dv >= b,  solved with a Lagrange multiplier (KKT)
5  Check          move the satellite with the burn (Newton gravity + RK4) and recompute the closest approach
"""
import numpy as np
import omm_data

MU = 398600.4418                        # Earth's gravity constant (km^3/s^2)
CFG = dict(d_safe=2.0, dv_max=1.0, lead=45, R=10.0,          # safe distance km, max burn m/s, minutes before TCA, hard-body radius m
           sig1=(0.1, 0.3, 0.1), sig2=(0.1, 0.3, 0.1))       # ASSUMED 1-sigma position errors (km): radial, along-track, cross-track


# ---------- 1. ENCOUNTER ----------
def encounter(p_row, q_row, tca, before=3600.0, after=900.0, h=2.0):
    """Both SGP4 paths from `before` seconds before the TCA to `after` seconds after it, every h seconds."""
    jd0 = omm_data.julian(tca) - before / 86400
    t = np.arange(0, before + after + h / 2, h)
    Rs, Vs = omm_data.positions(p_row, jd0, t)
    Rd, Vd = omm_data.positions(q_row, jd0, t)
    return dict(t=t, h=h, jd0=jd0, tca0=before, Rs=Rs, Vs=Vs, Rd=Rd, Vd=Vd)


# ---------- 2. CLOSEST APPROACH ----------
def interp(t, X, tq):                   # linear interpolation of a 3-vector between grid points
    return np.array([np.interp(tq, t, X[:, j]) for j in range(3)])


def closest_approach(t, Rs, Vs, Rd, Vd):
    """f(t) = |d|^2,  f'(t) = 2 d.d',  t_(k+1) = t_k - alpha f'(t_k),  alpha = 0.6 / f'',  f'' ~ 2|d'|^2"""
    D, DV = Rs - Rd, Vs - Vd
    i0 = int(np.argmin(np.einsum("ij,ij->i", D, D)))         # start at the closest grid point
    tk, alpha, hist = t[i0], 0.6 / (2 * DV[i0] @ DV[i0]), []
    for _ in range(200):
        d, dv = interp(t, D, tk), interp(t, DV, tk)
        grad = 2 * d @ dv
        tk = float(np.clip(tk - alpha * grad, t[0], t[-1])); hist.append((tk, float(d @ d)))
        if abs(alpha * grad) < 1e-6:                          # step smaller than 1 microsecond: stop
            break
    d, dv = interp(t, D, tk), interp(t, DV, tk)
    return dict(t=tk, d=d, dv=dv, miss=float(np.linalg.norm(d)), speed=float(np.linalg.norm(dv)), hist=np.array(hist))


# ---------- 3. COLLISION PROBABILITY ----------
def rtn_cov(r, v, sr, st, sn):          # 1-sigma errors along radial, along-track, cross-track -> 3x3 covariance
    R = r / np.linalg.norm(r); N = np.cross(r, v); N /= np.linalg.norm(N)
    Q = np.c_[R, np.cross(N, R), N]
    return Q @ np.diag([sr**2, st**2, sn**2]) @ Q.T


def plane(dv):                          # encounter plane: perpendicular to the relative velocity
    w = dv / np.linalg.norm(dv)
    e1 = np.cross(w, [1, 0, 0] if abs(w[0]) < .9 else [0, 1, 0]); e1 /= np.linalg.norm(e1)
    return w, np.c_[e1, np.cross(w, e1)]


def pc(d, dv, S3, R, n=200, mc=0):
    """Pc = integral of the 2-D Gaussian N(x; m, S) over the disc |x| <= R (polar grid). Optional Monte Carlo check."""
    _, B = plane(dv); m, S = B.T @ d, B.T @ S3 @ B
    rho, th = np.meshgrid((np.arange(n) + .5) * R / n, (np.arange(n) + .5) * 2 * np.pi / n)
    X = np.stack([rho * np.cos(th) - m[0], rho * np.sin(th) - m[1]], -1)
    pdf = np.exp(-.5 * np.einsum("...i,ij,...j", X, np.linalg.inv(S), X)) / (2 * np.pi * np.sqrt(np.linalg.det(S)))
    p = float(np.sum(pdf * rho) * (R / n) * (2 * np.pi / n))
    p_mc = float(np.mean(np.linalg.norm(np.random.default_rng(1).multivariate_normal(m, S, mc), axis=1) < R)) if mc else None
    return dict(pc=p, pc_mc=p_mc, m=m, S=S)


# ---------- 4. MOVING THE SATELLITE AFTER A BURN (Newton gravity + RK4) ----------
def acc(r):
    return -MU * r / (r @ r) ** 1.5


def rk4(r, v, h):
    a1 = acc(r);  r2, v2 = r + h / 2 * v,  v + h / 2 * a1
    a2 = acc(r2); r3, v3 = r + h / 2 * v2, v + h / 2 * a2
    a3 = acc(r3); r4, v4 = r + h * v3,     v + h * a3
    a4 = acc(r4)
    return r + h / 6 * (v + 2 * v2 + 2 * v3 + v4), v + h / 6 * (a1 + 2 * a2 + 2 * a3 + a4)


def propagate(r, v, T, h=2.0):
    n = max(int(round(abs(T) / h)), 1); h = T / n
    R, V = [np.array(r, float)], [np.array(v, float)]
    for _ in range(n):
        r2, v2 = rk4(R[-1], V[-1], h); R.append(r2); V.append(v2)
    return np.array(R), np.array(V)


def burn(sc, ib, dv):
    """Burn dv (m/s) at grid point ib. The SGP4 path stays the reference; RK4 gives only the CHANGE:
    new path = SGP4 + (RK4 with burn - RK4 without burn)."""
    T, r, v = sc["t"][-1] - sc["t"][ib], sc["Rs"][ib], sc["Vs"][ib]
    R1, V1 = propagate(r, v + np.asarray(dv) * 1e-3, T, sc["h"]); R0, V0 = propagate(r, v, T, sc["h"])
    Rn, Vn = sc["Rs"].copy(), sc["Vs"].copy(); Rn[ib:] += R1 - R0; Vn[ib:] += V1 - V0
    return Rn, Vn, R1 - R0


# ---------- 5. SMALLEST BURN: convex QP with KKT ----------
def linear_model(sc, ca, lead_s):
    """Burn at grid point ib (lead_s seconds before TCA). Matrix A: change of the TCA position per 1 m/s burn
    (3 small test burns). g = A^T n: how much the miss distance grows per 1 m/s along each axis."""
    h, t = sc["h"], sc["t"]; k = int(round(ca["t"] / h)); ib = max(1, k - int(round(lead_s / h)))
    r, v = sc["Rs"][ib], sc["Vs"][ib]
    R0 = propagate(r, v, t[k] - t[ib], h)[0][-1]
    A = np.zeros((3, 3))
    for j in range(3):                  # column j: change of position at TCA per 1 m/s burn along axis j
        e = np.zeros(3); e[j] = 1e-5
        A[:, j] = (propagate(r, v + e, t[k] - t[ib], h)[0][-1] - R0) / 0.01
    w, _ = plane(ca["dv"]); m = ca["d"] - (ca["d"] @ w) * w; m0 = float(np.linalg.norm(m))
    return ib, k, A, A.T @ (m / m0), m0


def plan(sc, ca, lead_s, d_safe, dv_max):
    """Linear model of the miss:  m(dv) ~ m0 + g.dv   (g from 3 small test burns, matrix A).
    QP:  min |dv|^2  s.t.  g.dv >= b = d_safe - m0.
    L = |dv|^2 - lam (g.dv - b)  ->  2 dv = lam g  ->  dv* = b g / |g|^2,  lam = 2b / |g|^2."""
    ib, k, A, g, m0 = linear_model(sc, ca, lead_s); t = sc["t"]; r, v = sc["Rs"][ib], sc["Vs"][ib]; target = d_safe
    b = d_safe - m0; keep = None
    for it in range(8):                 # solve the QP, check with the full path, re-scale b until it lands just outside d_safe
        dv, lam = (b * g / (g @ g), 2 * b / (g @ g)) if b > 0 else (np.zeros(3), 0.0)
        need = float(np.linalg.norm(dv)); ok = need <= dv_max
        used = dv if ok else dv * dv_max / need
        Rn, Vn, dR = burn(sc, ib, used); new = closest_approach(t, Rn, Vn, sc["Rd"], sc["Vd"])
        if need == 0 or not ok: break
        if new["miss"] >= d_safe - 1e-6:
            keep = (b, dv, lam, need, used, Rn, Vn, dR, new)
            if new["miss"] <= 1.05 * d_safe: break
        b *= 1.005 * (d_safe - m0) / max(new["miss"] - m0, 1e-3)      # the miss grows about linearly with the burn
    if keep and new["miss"] < d_safe - 1e-6 and ok: b, dv, lam, need, used, Rn, Vn, dR, new = keep
    status = "NO BURN NEEDED" if need == 0 else "SAFE" if new["miss"] >= d_safe - 1e-6 else "NOT ENOUGH FUEL"
    rh = r / np.linalg.norm(r); nh = np.cross(r, v); nh /= np.linalg.norm(nh); th = np.cross(nh, rh)
    kkt = dict(stationarity=float(np.linalg.norm(2 * dv - lam * g)), primal=float(g @ dv - b), lam=lam,
               slackness=float(lam * (g @ dv - b)))
    return dict(ib=ib, tb=float(t[ib]), k=k, A=A, g=g, b=b, m0=m0, dv=used, need=need, mag=float(np.linalg.norm(used)),
                rtn=[float(used @ rh), float(used @ th), float(used @ nh)], lam=lam, status=status,
                Rn=Rn, Vn=Vn, dR=dR, new=new, kkt=kkt, iters=it + 1)


def analyse(sc, cfg=CFG):
    """Whole analysis of one encounter: closest approach, Pc, smallest burn, Pc after the burn."""
    ca = closest_approach(sc["t"], sc["Rs"], sc["Vs"], sc["Rd"], sc["Vd"]); k = int(round(ca["t"] / sc["h"]))
    S = rtn_cov(sc["Rs"][k], sc["Vs"][k], *cfg["sig1"]) + rtn_cov(sc["Rd"][k], sc["Vd"][k], *cfg["sig2"])  # errors add
    pr = pc(ca["d"], ca["dv"], S, cfg["R"] / 1000)
    mp = plan(sc, ca, cfg["lead"] * 60, cfg["d_safe"], cfg["dv_max"])
    pr2 = pc(mp["new"]["d"], mp["new"]["dv"], S, cfg["R"] / 1000) if mp["need"] > 0 else pr
    return dict(ca=ca, S=S, pc=pr["pc"], mp=mp, pc_after=pr2["pc"])


def energy_check(h=10.0, alt=700):      # RK4 vs Euler: energy error over one orbit (why RK4)
    a = 6378.137 + alt; r, v = np.array([a, 0, 0.]), np.array([0, np.sqrt(MU / a), 0]); E0 = v @ v / 2 - MU / a
    re, ve, out = r.copy(), v.copy(), {"rk4": [], "euler": []}
    for _ in range(int(7000 / h)):
        r, v = rk4(r, v, h); re, ve = re + h * ve, ve + h * acc(re)
        out["rk4"].append(abs((v @ v / 2 - MU / np.linalg.norm(r) - E0) / E0))
        out["euler"].append(abs((ve @ ve / 2 - MU / np.linalg.norm(re) - E0) / E0))
    return {k: np.array(x) for k, x in out.items()}
