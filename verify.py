"""Independent checks: each result is compared with something the method itself did not use.
Also writes results/verify_events.csv (brute-force comparison for every rebuildable CDM event).     run:  python verify.py"""
import os, numpy as np, pandas as pd
from scipy import integrate
from scipy.optimize import minimize
import omm_data, satcat_data, cdm_data, orbit_math as om

os.makedirs("results", exist_ok=True)
ok = True
def check(name, cond, info=""):
    global ok; ok &= bool(cond); print(f"[{'PASS' if cond else 'FAIL'}] {name} {info}")

# 1 orbit model: two-body circle, exact answer known
a = 6378.137 + 700; per = 2 * np.pi * np.sqrt(a**3 / om.MU)
R, _ = om.propagate([a, 0, 0], [0, np.sqrt(om.MU / a), 0], per, 2.0)
check("RK4 returns to the start after one period", np.linalg.norm(R[-1] - R[0]) < 1e-3, f"({np.linalg.norm(R[-1] - R[0]) * 1e3:.3f} m)")
e = om.energy_check(); check("RK4 energy error far below Euler", e["rk4"][-1] < 1e-8 < e["euler"][-1], f"(RK4 {e['rk4'][-1]:.1e}, Euler {e['euler'][-1]:.1e})")

# 2 the three datasets
cat, info = omm_data.load_omm(); cat = satcat_data.add_type_and_country(cat, satcat_data.load_satcat())
ev, cinfo = cdm_data.load_cdm(); use = cdm_data.usable_events(ev, cat)
check("Catalogue has one record per NORAD ID", cat.index.is_unique, f"({len(cat):,} objects)")
check("No decayed object kept", cat.DECAY_DATE.isna().all())
check("Every object has a type and a country", cat.TYPE.isin(satcat_data.TYPES).all() and cat.COUNTRY.notna().all())
check("CDM updates grouped into events", cinfo["events"] < cinfo["rows"], f"({cinfo['rows']:,} CDMs -> {cinfo['events']} events)")
check("Risk labels follow the dataset Pc", all(cdm_data.risk(p) == r for p, r in zip(ev.PC, ev.RISK)))

# 3 every rebuildable event: closest approach, burn, checks
rows, scs = [], {}
for i, x in use.iterrows():
    pid, qid = (x.SAT_1_ID, x.SAT_2_ID) if x.SAT1_OBJECT_TYPE == "PAYLOAD" else (x.SAT_2_ID, x.SAT_1_ID)
    sc = om.encounter(cat.loc[pid], cat.loc[qid], x.TCA); out = om.analyse(sc); ca, mp = out["ca"], out["mp"]; scs[i] = (sc, out)
    tt = sc["jd0"] + (sc["tca0"] + np.arange(-300, 300, .002)) / 86400; J, F = np.floor(tt), tt - np.floor(tt)   # brute force, 2 ms grid
    _, r1, _ = omm_data.satrec(cat.loc[pid]).sgp4_array(J, F); _, r2, _ = omm_data.satrec(cat.loc[qid]).sgp4_array(J, F)
    d = np.linalg.norm(r1 - r2, axis=1); k = int(np.argmin(d))
    rows.append(dict(pid=pid, qid=qid, protected=cat.loc[pid].OBJECT_NAME, threat=cat.loc[qid].OBJECT_NAME, threat_type=cat.loc[qid].TYPE, risk=x.RISK,
                     cdm_miss_km=x.MIN_RNG / 1000, cdm_pc=x.PC, gd_miss_km=ca["miss"], brute_miss_km=float(d[k]),
                     gd_tca_s=ca["t"] - sc["tca0"], brute_tca_s=(tt[k] - sc["jd0"]) * 86400 - sc["tca0"], gd_iters=len(ca["hist"]),
                     v_rel=ca["speed"], our_pc=out["pc"], dv_ms=mp["mag"], new_miss_km=mp["new"]["miss"], our_pc_after=out["pc_after"],
                     status=mp["status"], lam=mp["lam"]))
res = pd.DataFrame(rows); res.to_csv("results/verify_events.csv", index=False)
err = (res.gd_miss_km - res.brute_miss_km).abs().max()
check("Gradient descent miss = SGP4 brute force (2 ms grid)", err < 1e-3, f"(worst {err * 1e3:.2f} m over {len(res)} events)")
small = res[res.cdm_miss_km < 1.0]
check("Our TCA agrees with the CDM TCA within 1 s (CDM miss < 1 km)", small.gd_tca_s.abs().max() < 1.0, f"(worst {small.gd_tca_s.abs().max():.2f} s)")
need = res[res.status != "NO BURN NEEDED"]
check("Every SAFE burn really reaches the safe distance after re-propagation", (res[res.status == "SAFE"].new_miss_km >= om.CFG["d_safe"] - 1e-6).all(),
      f"({(res.status == 'SAFE').sum()} of {len(need)} burns)")
print(f"       median |our miss - CDM miss| = {(res.gd_miss_km - res.cdm_miss_km).abs().median() * 1000:.0f} m (public orbits vs Space-Track's own data)")

# 4 collision probability vs exact formula, SciPy and Monte Carlo
S, dv = .3**2 * np.eye(3), np.array([0, 0, 8.])
p0 = om.pc(np.zeros(3), dv, S, .05)["pc"]; ex = 1 - np.exp(-.05**2 / (2 * .3**2))
check("Pc centred, equal spread = 1 - exp(-R^2/2s^2)", abs(p0 - ex) / ex < 1e-3, f"({p0:.5e} vs {ex:.5e})")
p1 = om.pc(np.array([.4, 0, 0]), dv, S, .05, mc=1_000_000)
q, _ = integrate.dblquad(lambda y, x: np.exp(-((x - .4)**2 + y**2) / .18) / (2 * np.pi * .09), -.05, .05,
                         lambda x: -np.sqrt(.0025 - x * x), lambda x: np.sqrt(.0025 - x * x))
check("Pc offset = SciPy dblquad", abs(p1["pc"] - q) / q < 1e-3, f"({p1['pc']:.4e} vs {q:.4e})")
check("Pc offset = Monte Carlo (1 million samples)", abs(p1["pc_mc"] - q) / q < .1, f"({p1['pc_mc']:.4e})")

# 5 burn on the default event (HIGH, safe after the burn, rebuilt miss closest to the CDM)
cand = res[(res.risk == "HIGH") & (res.status == "SAFE")]; i = int((cand.gd_miss_km * 1000 - cand.cdm_miss_km * 1000).abs().idxmin())
sc, out = scs[i]; mp = out["mp"]; print(f"       default event: {res.protected[i]} vs {res.threat[i]}")
check("KKT: 2 dv = lam g (stationarity)", mp["kkt"]["stationarity"] < 1e-10)
check("KKT: constraint active, lam >= 0, complementary slackness", abs(mp["kkt"]["primal"]) < 1e-9 and mp["lam"] >= 0 and abs(mp["kkt"]["slackness"]) < 1e-9)
sl = minimize(lambda x: x @ x, np.zeros(3), constraints=[{"type": "ineq", "fun": lambda x: mp["g"] @ x - mp["b"]}], method="SLSQP").x
check("Closed form = SciPy SLSQP", np.allclose(sl, mp["dv"], atol=1e-4))
try:
    import cvxpy as cp
    x = cp.Variable(3); cp.Problem(cp.Minimize(cp.sum_squares(x)), [mp["g"] @ x >= mp["b"]]).solve()
    check("Closed form = CVXPY", np.allclose(x.value, mp["dv"], atol=1e-5), f"({mp['mag']:.4f} m/s)")
except ImportError:
    print("[SKIP] CVXPY not installed")
lim = om.plan(sc, out["ca"], om.CFG["lead"] * 60, om.CFG["d_safe"], 0.05)
check("Too small Δv limit -> NOT ENOUGH FUEL, limit respected", lim["status"] == "NOT ENOUGH FUEL" and lim["mag"] <= .05 + 1e-12)
fine = om.encounter(cat.loc[res.pid[i]], cat.loc[res.qid[i]], use.TCA[i], h=0.5)
check("2 s grid with linear interpolation = 0.5 s grid", abs(om.closest_approach(fine["t"], fine["Rs"], fine["Vs"], fine["Rd"], fine["Vd"])["miss"]
      - out["ca"]["miss"]) < 1e-3)

# 6 quantum: Grover search over the 16 fixed burns of the default event
import quantum as qm
cands = qm.candidates(sc, out["ca"], om.CFG["d_safe"], om.CFG["dv_max"]); marked = [c["k"] for c in cands if c["safe"]]
check("Oracle from X and MCZ = sign flip on the safe burns only", np.allclose(np.diag(qm.oracle(marked)), [-1 if k in marked else 1 for k in range(16)]))
check("Diffusion operator is unitary", np.allclose(qm.DIFF @ qm.DIFF.T, np.eye(16)))
st = qm.run_steps(marked)
check("Chance of a safe burn = sin^2((2r+1) theta)", abs(st["p_safe"] - st["p_formula"]) < 1e-5, f"({len(marked)} safe of 16: {len(marked) / 16:.1%} -> {st['p_safe']:.1%})")
true_best = min((c for c in cands if c["safe"]), key=lambda c: c["dv"])["k"]
hits = sum(qm.cheapest(cands, np.random.default_rng(s))[1]["k"] == true_best for s in range(300))
check("Minimum search finds the cheapest safe burn", hits == 300, f"({hits}/300 runs, |{true_best:04b}>)")
check("Every safe quantum burn really reaches the safe distance", all(c["miss"] >= om.CFG["d_safe"] - 1e-6 for c in cands if c["safe"]))
check("Normal QP burn is not more expensive than the quantum pick", mp["mag"] <= cands[true_best]["dv"] + 1e-9, f"({mp['mag']:.3f} vs {cands[true_best]['dv']:.3f} m/s)")
try:
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector
    qc = QuantumCircuit(4); qc.h(range(4))
    for _ in range(st["steps"]):
        for k in marked:
            z = [3 - i for i, b in enumerate(format(k, "04b")) if b == "0"]
            if z: qc.x(z)
            qc.h(3); qc.mcx([0, 1, 2], 3); qc.h(3)
            if z: qc.x(z)
        qc.h(range(4)); qc.x(range(4)); qc.h(3); qc.mcx([0, 1, 2], 3); qc.h(3); qc.x(range(4)); qc.h(range(4))
    check("Our gate matrices = Qiskit circuit", np.allclose(Statevector(qc).probabilities(), st["final"], atol=1e-6))
except ImportError:
    print("[SKIP] Qiskit not installed (optional)")

# 7 the 2009 collision (if the history file is present)
if os.path.exists("data/collision_2009.csv"):
    h = omm_data.load_history("data/collision_2009.csv", [24946, 22675], "2009-02-10 16:56:00")
    check("History file has both IRIDIUM 33 and COSMOS 2251 before the collision", {24946, 22675} <= set(h.index),
          f"(epochs {', '.join(str(t)[:16] for t in h.EPOCH)})")
    from run import Data
    tc = Data.find_tca(h.loc[24946], h.loc[22675], "2009-02-10 16:56:00"); s9 = om.encounter(h.loc[24946], h.loc[22675], tc); o9 = om.analyse(s9)
    t9 = tc + pd.Timedelta(seconds=o9["ca"]["t"] - s9["tca0"]); dt9 = (t9 - pd.Timestamp("2009-02-10 16:55:59.82")).total_seconds()
    check("Rebuilt collision time = recorded 16:55:59.82 UTC (Shepperd 2023) within 1 s", abs(dt9) < 1.0,
          f"({str(t9)[11:22]} UTC, {dt9:+.2f} s; public-orbit miss {o9['ca']['miss'] * 1000:.0f} m at {o9['ca']['speed']:.1f} km/s)")
    check("A burn moves Iridium 33 outside the safe distance", o9["mp"]["status"] == "SAFE", f"({o9['mp']['mag']:.3f} m/s -> {o9['mp']['new']['miss']:.2f} km)")
print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
