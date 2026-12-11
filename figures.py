"""All graphs, heatmaps and the confusion matrices for the report and slides, made from the program's real outputs.
Saves PNG files in results/figures and CSV tables in results/.        run:  python figures.py   (about 1-2 minutes)"""
import os, sys, time, warnings, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import omm_data, satcat_data, cdm_data, orbit_math as om, quantum as qm

warnings.filterwarnings("ignore")
COL = "--report" in sys.argv           # --report: one-column (3.4 in) versions with panels stacked, for the IEEE report
OUT = "results/figures_report" if COL else "results/figures"; os.makedirs(OUT, exist_ok=True)
def panels(n, h, w=6.8):
    """n panels side by side on slides; stacked vertically for the report column."""
    return plt.subplots(n, 1, figsize=(3.4, h * n * (.95 if n < 3 else .8))) if COL else plt.subplots(1, n, figsize=(w, h))
def wide(h): return plt.subplots(figsize=(3.4, h * 1.15) if COL else (6.8, h))
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7, "figure.dpi": 110,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight", "savefig.dpi": 220})
BLUE, RED, ORANGE, GREEN, GREY, PURPLE = "#2b7bd6", "#d64545", "#f08a24", "#2e9e6a", "#7d8794", "#7b4fd6"
def save(fig, name):
    if COL: fig.tight_layout(h_pad=1.2)
    fig.savefig(f"{OUT}/{name}.png"); plt.close(fig); print(f"  saved {OUT}/{name}.png")
t0 = time.time()

print("[1] Loading the three datasets")
cat = satcat_data.add_type_and_country(omm_data.load_omm()[0], satcat_data.load_satcat())
ev, cinfo = cdm_data.load_cdm(); use = cdm_data.usable_events(ev, cat)

print("[2] Population figures")
fig, ax = panels(2, 2.3)
tc = cat.TYPE.value_counts().reindex(satcat_data.TYPES)
ax[0].bar(["Payload", "Debris", "Rocket\nbody", "Unknown"], tc.values, color=["#5aa9e6", ORANGE, "#e6b800", GREY])
for i, v in enumerate(tc.values): ax[0].text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=7)
ax[0].set_title("(a) Objects in orbit by type (OMM + SATCAT)"); ax[0].set_ylabel("objects")
cc = cat.COUNTRY.value_counts().head(8)[::-1]
ax[1].barh([{"PRC": "China", "CIS": "Russia (CIS)", "US": "USA", "UK": "UK", "JPN": "Japan", "FR": "France", "IND": "India"}.get(c, c) for c in cc.index], cc.values, color=BLUE)
for i, v in enumerate(cc.values): ax[1].text(v, i, f" {v:,}", va="center", fontsize=7)
ax[1].set_title("(b) Top 8 owners"); ax[1].set_xlabel("objects")
save(fig, "fig01_population")

a = np.cbrt(om.MU / (cat.MEAN_MOTION * 2 * np.pi / 86400) ** 2); hp = a * (1 - cat.ECCENTRICITY) - 6378.137
fig, ax = plt.subplots(figsize=(3.4, 2.2)); bins = np.arange(150, 2050, 50)
ax.hist([hp[cat.TYPE == t].clip(150, 2000) for t in satcat_data.TYPES], bins=bins, stacked=True, color=["#5aa9e6", ORANGE, "#e6b800", GREY],
        label=["Payload", "Debris", "Rocket body", "Unknown"])
ax.set_xlabel("perigee altitude (km)"); ax.set_ylabel("objects"); ax.legend(frameon=False); ax.set_title("Low Earth orbit is crowded below 1,000 km")
save(fig, "fig02_altitude")

print("[3] CDM risk figures")
fig, ax = panels(2, 2.2)
pc = ev.PC.dropna(); ax[0].hist(np.log10(pc), bins=30, color=GREY)
for x, c, l in [(-3, RED, "HIGH"), (-4, "#e6b800", "MEDIUM")]: ax[0].axvline(x, color=c, ls="--", lw=1); ax[0].text(x + .05, ax[0].get_ylim()[1] * .9, l, color=c, fontsize=7)
ax[0].set_xlabel("log10(Pc) from the CDM file"); ax[0].set_ylabel("events"); ax[0].set_title("(a) Collision probability of 556 events")
rk = ev.RISK.value_counts().reindex(["HIGH", "MEDIUM", "LOW", "NOT REPORTED"]).fillna(0).astype(int)
ax[1].bar(["HIGH", "MEDIUM", "LOW", "No Pc"], rk.values, color=[RED, "#e6b800", GREEN, GREY])
for i, v in enumerate(rk.values): ax[1].text(i, v, str(v), ha="center", va="bottom", fontsize=7)
ax[1].set_title("(b) Risk class from the dataset"); save(fig, "fig03_cdm_risk")

print("[4] Rebuilding every usable CDM event (closest approach + smallest burn)")
rows, scs = [], {}
for i, x in use.iterrows():
    pid, qid = (x.SAT_1_ID, x.SAT_2_ID) if x.SAT1_OBJECT_TYPE == "PAYLOAD" else (x.SAT_2_ID, x.SAT_1_ID)
    sc = om.encounter(cat.loc[pid], cat.loc[qid], x.TCA); out = om.analyse(sc); scs[i] = (sc, out)
    rows.append(dict(protected=cat.loc[pid].OBJECT_NAME, threat=cat.loc[qid].OBJECT_NAME, cdm_risk=x.RISK, cdm_miss_km=x.MIN_RNG / 1000,
                     cdm_pc=x.PC, our_miss_km=out["ca"]["miss"], tca_diff_s=out["ca"]["t"] - sc["tca0"], v_rel=out["ca"]["speed"],
                     our_pc=out["pc"], our_risk=cdm_data.risk(out["pc"]), dv_ms=out["mp"]["mag"], new_miss_km=out["mp"]["new"]["miss"],
                     pc_after=out["pc_after"], status=out["mp"]["status"]))
res = pd.DataFrame(rows); res.to_csv("results/events_analysis.csv", index=False); print("  saved results/events_analysis.csv")
cand = res[(res.cdm_risk == "HIGH") & (res.status == "SAFE")]; d0 = int((cand.our_miss_km - cand.cdm_miss_km).abs().idxmin())
sc, out = scs[d0]; ca, mp = out["ca"], out["mp"]
print(f"  default event: {res.protected[d0]} vs {res.threat[d0]}")

fig, ax = panels(2, 2.4)
ax[0].scatter(res.cdm_miss_km * 1000, res.our_miss_km * 1000, c=[RED if r == "HIGH" else "#e6b800" if r == "MEDIUM" else GREY for r in res.cdm_risk], s=16)
m = max(res.cdm_miss_km.max(), res.our_miss_km.max()) * 1000; ax[0].plot([0, m], [0, m], color="k", lw=.7, ls="--")
ax[0].set_xlabel("CDM miss distance (m)"); ax[0].set_ylabel("our miss distance (m)"); ax[0].set_title("(a) Our rebuild vs the CDM (23 events)")
ax[1].bar(range(len(res)), res.tca_diff_s, color=BLUE); ax[1].axhline(0, color="k", lw=.6)
ax[1].set_xlabel("event"); ax[1].set_ylabel("our TCA - CDM TCA (s)"); ax[1].set_title("(b) Time of closest approach difference")
save(fig, "fig04_validation")

print("[5] Gradient descent and distance curves")
h = ca["hist"]; fig, ax = panels(2, 2.2)
ax[0].semilogy(range(1, len(h) + 1), np.maximum(np.abs(h[:, 0] - ca["t"]), 1e-7), "o-", color=BLUE, ms=3)
ax[0].set_xlabel("iteration k"); ax[0].set_ylabel("|t_k - t*| (s)"); ax[0].set_title("(a) Gradient descent converges")
ax[1].plot(range(1, len(h) + 1), np.sqrt(h[:, 1]) * 1000, "o-", color=RED, ms=3)
ax[1].set_xlabel("iteration k"); ax[1].set_ylabel("distance (m)"); ax[1].set_title("(b) Distance at the current t_k")
save(fig, "fig05_gradient_descent")

t = (sc["t"] - sc["tca0"]) / 60; d_no = np.linalg.norm(sc["Rs"] - sc["Rd"], axis=1); d_b = np.linalg.norm(mp["Rn"] - sc["Rd"], axis=1)
fig, ax = panels(2, 2.3)
for a_, lim in [(ax[0], None), (ax[1], (-1.5, 1.5))]:
    sel = slice(None) if lim is None else (t > lim[0]) & (t < lim[1])
    a_.semilogy(t[sel], d_b[sel], color=BLUE, lw=2.2, alpha=.8, label=f"with burn: {mp['new']['miss']:.2f} km")
    a_.semilogy(t[sel], d_no[sel], color=RED, lw=1, ls="--", label=f"without burn: {ca['miss'] * 1000:.0f} m")
    a_.axhline(om.CFG["d_safe"], color="#e6b800", ls="--", lw=1, label="safe distance 2 km"); a_.set_xlabel("minutes from TCA")
ax[0].axvline((mp["tb"] - sc["tca0"]) / 60, color=BLUE, lw=.8, ls=":"); ax[0].text((mp["tb"] - sc["tca0"]) / 60 + .5, 3e3, "burn", color=BLUE, fontsize=7)
ax[0].set_ylabel("distance (km)"); ax[0].set_title(f"(a) {res.protected[d0]} vs {res.threat[d0]}"); ax[0].legend(frameon=False, loc="lower left")
ax[1].set_title("(b) Zoom: ±1.5 min around TCA"); save(fig, "fig06_distance_time")

print("[6] Heatmap: burn size vs lead time and safe distance")
leads, safes = np.arange(10, 56, 5), np.arange(.5, 4.01, .5); H = np.full((len(safes), len(leads)), np.nan); rows2 = []
for j, L in enumerate(leads):
    for i, ds in enumerate(safes):
        p = om.plan(sc, ca, L * 60, ds, 5.0); H[i, j] = p["mag"] if p["status"] == "SAFE" else 0.0 if p["status"] == "NO BURN NEEDED" else np.nan
        rows2.append(dict(lead_min=L, d_safe_km=ds, dv_ms=p["mag"], new_miss_km=p["new"]["miss"], status=p["status"]))
pd.DataFrame(rows2).to_csv("results/heatmap_dv.csv", index=False)
fig, ax = plt.subplots(figsize=(3.4, 2.6)); ax.set_facecolor("#e9e9e9"); Hm = np.where(H > 0, H, np.nan)
im = ax.imshow(Hm, origin="lower", aspect="auto", cmap="viridis", norm=LogNorm())
ax.set_xticks(range(len(leads)), leads); ax.set_yticks(range(len(safes)), [f"{s:.1f}" for s in safes])
for i in range(len(safes)):
    for j in range(len(leads)):
        v = H[i, j]; txt = ">5" if v != v else "0" if v == 0 else f"{v:.2f}"
        ax.text(j, i, txt, ha="center", va="center", fontsize=5.2, color="k" if (v != v or v == 0 or v >= np.nanmedian(Hm)) else "w")
ax.set_xlabel("burn time before TCA (min)"); ax.set_ylabel("safe distance (km)"); ax.set_title("Smallest burn Δv (m/s); 0 = no burn, >5 = too late")
fig.colorbar(im, ax=ax, shrink=.85); save(fig, "fig07_heatmap_dv")

print("[7] Heatmap: collision probability density in the encounter plane")
pr = om.pc(ca["d"], ca["dv"], out["S"], om.CFG["R"] / 1000); mu, S = pr["m"] * 1000, pr["S"] * 1e6
g = np.linspace(-1500, 1500, 301); X, Y = np.meshgrid(g, g); P = np.stack([X - mu[0], Y - mu[1]], -1)
pdf = 1e6 * np.exp(-.5 * np.einsum("...i,ij,...j", P, np.linalg.inv(S), P)) / (2 * np.pi * np.sqrt(np.linalg.det(S)))
fig, ax = plt.subplots(figsize=(3.4, 2.8)); im = ax.imshow(pdf, extent=[g[0], g[-1], g[0], g[-1]], origin="lower", cmap="magma")
ax.add_patch(plt.Circle((0, 0), 80, fill=False, color="cyan", lw=1.2)); ax.plot(*mu, "w+", ms=8)
ax.text(-1450, -1400, "cyan circle: collision disc\n(R = 10 m, drawn 8x larger)\n+ : predicted miss point", color="cyan", fontsize=6)
ax.set_xlabel("encounter plane x (m)"); ax.set_ylabel("encounter plane y (m)"); ax.set_title(f"Position uncertainty, Pc = {out['pc']:.1e}")
fig.colorbar(im, ax=ax, shrink=.85, label="density (×10⁻⁶ per m²)"); save(fig, "fig08_heatmap_pc")

print("[8] Heatmap: Pc vs miss distance and uncertainty size")
miss, scale = np.linspace(.05, 2.0, 40), np.linspace(.25, 3, 40); PC = np.zeros((40, 40))
for i, s_ in enumerate(scale):
    for j, m_ in enumerate(miss): PC[i, j] = om.pc(uni := ca["d"] / np.linalg.norm(ca["d"]) * m_, ca["dv"], out["S"] * s_ ** 2, om.CFG["R"] / 1000, n=80)["pc"]
fig, ax = plt.subplots(figsize=(3.4, 2.5)); im = ax.imshow(np.maximum(PC, 1e-12), origin="lower", aspect="auto", extent=[miss[0], miss[-1], scale[0], scale[-1]],
                                                           cmap="inferno", norm=LogNorm(1e-8, PC.max()))
cs = ax.contour(miss, scale, PC, levels=[1e-4, 1e-3], colors=["#ffd166", "#ff5d5d"], linewidths=1)
ax.clabel(cs, fmt={1e-4: "MEDIUM", 1e-3: "HIGH"}, fontsize=6); ax.plot(ca["miss"], 1, "c*", ms=8)
ax.set_xlabel("miss distance (km)"); ax.set_ylabel("uncertainty scale (x assumed σ)"); ax.set_title("Collision probability Pc")
fig.colorbar(im, ax=ax, shrink=.85); save(fig, "fig09_heatmap_pc_sensitivity")

print("[9] Confusion matrices")
def cmat(a, b, ra, cb): return np.array([[int(((a == r) & (b == c)).sum()) for c in cb] for r in ra])
rows_r, cols_r = ["HIGH", "MEDIUM", "NOT REPORTED"], ["HIGH", "MEDIUM", "LOW"]
cm1 = cmat(res.cdm_risk, res.our_risk, rows_r, cols_r)
zin = lambda m: np.where(m < om.CFG["d_safe"], "inside", "outside")
cm2 = cmat(zin(res.cdm_miss_km), zin(res.our_miss_km), ["inside", "outside"], ["inside", "outside"])
cm3 = cmat(zin(res.our_miss_km), zin(res.new_miss_km), ["inside", "outside"], ["inside", "outside"])
fig, ax = panels(3, 2.4, 7.0)
for a_, cm, rl, cl, xl, yl, title in [
        (ax[0], cm2, ["inside 2 km", "outside"], ["inside 2 km", "outside"], "our miss", "CDM miss", "(a) Safety zone: CDM vs ours"),
        (ax[1], cm1, ["HIGH", "MEDIUM", "no Pc"], cols_r, "our model (assumed σ)", "CDM dataset", "(b) Risk class: CDM vs our Pc"),
        (ax[2], cm3, ["inside 2 km", "outside"], ["inside 2 km", "outside"], "after burn", "before burn", "(c) Before vs after the burn")]:
    a_.imshow(cm, cmap="Blues"); a_.set_xticks(range(len(cl)), cl, fontsize=6.5); a_.set_yticks(range(len(rl)), rl, fontsize=6.5)
    for i_ in range(cm.shape[0]):
        for j_ in range(cm.shape[1]): a_.text(j_, i_, cm[i_, j_], ha="center", va="center", color="w" if cm[i_, j_] > cm.max() / 2 else "k", fontsize=9)
    a_.set_xlabel(xl); a_.set_ylabel(yl); a_.set_title(title)
fig.tight_layout(); save(fig, "fig10_confusion")
acc2 = np.trace(cm2) / cm2.sum(); rep = cm1[:2].sum(); acc1 = (cm1[0, 0] + cm1[1, 1]) / rep
pd.DataFrame(dict(matrix=["safety zone CDM vs ours", "risk class CDM vs our Pc (reported Pc only)", "inside before burn", "inside after burn"],
                  value=[acc2, acc1, int(cm3[0].sum()), int(cm3[:, 0].sum())])).to_csv("results/confusion_summary.csv", index=False)
print(f"  safety-zone agreement {acc2:.0%}; risk-class agreement {acc1:.0%} of {rep}; inside zone before {cm3[0].sum()} -> after {cm3[:, 0].sum()}")

print("[10] Burn for every event")
fig, ax = wide(2.2); o = res.sort_values("dv_ms", ascending=False)
ax.bar(range(len(o)), o.dv_ms, color=[GREEN if s == "SAFE" else GREY for s in o.status])
ax.set_xticks(range(len(o)), [p[:12] for p in o.protected], rotation=70, fontsize=6); ax.set_ylabel("Δv (m/s)")
ax.set_title("Smallest burn per event, 45 min before TCA" + ("\n" if COL else " ") + "(grey: no burn needed, already outside 2 km)"); save(fig, "fig11_dv_all_events")

print("[11] RK4 vs Euler")
e = om.energy_check(); fig, ax = plt.subplots(figsize=(3.4, 2.0)); tt = np.arange(1, len(e["rk4"]) + 1) * 10 / 60
ax.semilogy(tt, e["euler"], color=RED, label="Euler"); ax.semilogy(tt, np.maximum(e["rk4"], 1e-16), color=BLUE, label="RK4")
ax.set_xlabel("time (min), step 10 s"); ax.set_ylabel("relative energy error"); ax.legend(frameon=False); ax.set_title("Why RK4: energy is kept over one orbit")
save(fig, "fig12_rk4_euler")

print("[12] Quantum figures")
cands = qm.candidates(sc, ca, om.CFG["d_safe"], om.CFG["dv_max"]); marked = [c["k"] for c in cands if c["safe"]]
st = qm.run_steps(marked); pd.DataFrame([{k: v for k, v in c.items() if k != "u"} for c in cands]).to_csv("results/quantum_candidates.csv", index=False)
G = np.array([[c["dv"] if c["dv"] is not None and c["dv"] < 20 else np.nan for c in cands[4 * r:4 * r + 4]] for r in range(4)])
fig, ax = panels(2, 2.5)
im = ax[0].imshow(G, cmap="viridis_r", norm=LogNorm()); ax[0].set_xticks(range(4), ["fwd", "back", "up", "down"] if COL else qm.DIRS); ax[0].set_yticks(range(4), [f"{l} min" for l in qm.LEADS])
for r in range(4):
    for c_ in range(4):
        cc_ = cands[4 * r + c_]; txt = "—" if cc_["dv"] is None else (f"{cc_['dv']:.2f}" if cc_["dv"] < 20 else ">20")
        dark = cc_["dv"] is not None and cc_["dv"] > 2
        ax[0].text(c_, r, txt + ("\nSAFE" if cc_["safe"] else ""), ha="center", va="center", fontsize=6.5, color="w" if dark else "k", fontweight="bold" if cc_["safe"] else None)
ax[0].set_title("(a) Δv of the 16 fixed burns (m/s)"); fig.colorbar(im, ax=ax[0], shrink=.8)
rs = np.arange(0, 6); s0, O = qm.start(), qm.oracle(marked); A = []
for r in rs:
    s_ = s0.copy()
    for _ in range(r): s_ = qm.DIFF @ (O @ s_)
    A.append(np.abs(s_) ** 2)
im = ax[1].imshow(np.array(A).T, aspect="auto", cmap="Purples", origin="lower"); ax[1].set_xticks(rs); ax[1].set_xlabel("Grover steps r")
ax[1].set_yticks(range(16), [format(k, "04b") + (" *" if k in marked else "") for k in range(16)], fontsize=5.5)
ax[1].set_title("(b) Probability of each state (* = safe)"); fig.colorbar(im, ax=ax[1], shrink=.8); save(fig, "fig13_quantum_heatmaps")

fig, ax = panels(2, 2.2); x = np.arange(16); col = [GREEN if k in marked else GREY for k in x]
ax[0].bar(x - .2, st["start"], .4, color="#c8c8c8", label="start"); ax[0].bar(x + .2, st["final"], .4, color=col, label="after 1 step")
ax[0].set_xticks(x, [format(k, "04b") for k in x], rotation=90, fontsize=5.5); ax[0].set_ylabel("probability"); ax[0].legend(frameon=False)
ax[0].set_title(f"(a) {len(marked)} safe burns: {len(marked) / 16:.1%} → {st['p_safe']:.1%}")
th = st["theta"]; rf = np.linspace(0, 5, 300)
ax[1].plot(rf, np.sin((2 * rf + 1) * th) ** 2, "-", color=PURPLE, label="sin²((2r+1)θ)")
ax[1].plot(rs, [sum(a_[k] for k in marked) for a_ in A], "o", color="k", ms=4, label="simulated (our gates)")
ax[1].set_xlabel("Grover steps r"); ax[1].set_ylabel("P(safe)"); ax[1].legend(frameon=False); ax[1].set_title("(b) Simulation on the formula")
save(fig, "fig14_quantum_grover")
rounds, best = qm.cheapest(cands, np.random.default_rng(1))
pd.DataFrame(dict(item=["safe burns M", "theta", "steps", "P_start", "P_after", "best_state", "best_dv", "qp_dv"],
                  value=[len(marked), th, st["steps"], len(marked) / 16, st["p_safe"], format(best["k"], "04b"), best["dv"], mp["mag"]])).to_csv("results/quantum_summary.csv", index=False)
if os.path.exists("data/collision_2009.csv"):
    print("[13] The 2009 collision: Iridium 33 and Cosmos 2251")
    from run import Data
    hh = omm_data.load_history("data/collision_2009.csv", [24946, 22675], "2009-02-10 16:56:00")
    tc = Data.find_tca(hh.loc[24946], hh.loc[22675], "2009-02-10 16:56:00"); s9 = om.encounter(hh.loc[24946], hh.loc[22675], tc); o9 = om.analyse(s9)
    t9 = (s9["t"] - s9["tca0"]) / 60; m9 = o9["mp"]
    fig, ax = panels(2, 2.3)
    for a_, lim in [(ax[0], None), (ax[1], (-1.5, 1.5))]:
        sel = slice(None) if lim is None else (t9 > lim[0]) & (t9 < lim[1])
        a_.semilogy(t9[sel], np.linalg.norm(m9["Rn"] - s9["Rd"], axis=1)[sel], color=BLUE, lw=2.2, alpha=.8, label=f"with burn: {m9['new']['miss']:.2f} km")
        a_.semilogy(t9[sel], np.linalg.norm(s9["Rs"] - s9["Rd"], axis=1)[sel], color=RED, lw=1, ls="--", label=f"public orbits: {o9['ca']['miss'] * 1000:.0f} m (they collided)")
        a_.axhline(om.CFG["d_safe"], color="#e6b800", ls="--", lw=1); a_.set_xlabel("minutes from 16:56 UTC, 10 Feb 2009")
    ax[0].set_ylabel("distance (km)"); ax[0].legend(frameon=False, loc="lower left"); ax[0].set_title("(a) Iridium 33 vs Cosmos 2251")
    ax[1].set_title("(b) Zoom: ±1.5 min"); save(fig, "fig15_collision_2009")
    pd.DataFrame(dict(item=["tca_utc", "miss_km", "v_rel_kms", "pc_model", "dv_ms", "new_miss_km", "pc_after"],
                      value=[str(tc + pd.Timedelta(seconds=o9["ca"]["t"] - s9["tca0"])), o9["ca"]["miss"], o9["ca"]["speed"], o9["pc"], m9["mag"],
                             m9["new"]["miss"], o9["pc_after"]])).to_csv("results/collision_2009_summary.csv", index=False)
print(f"\nDone in {time.time() - t0:.0f} s. Figures in {OUT}, tables in results/")
