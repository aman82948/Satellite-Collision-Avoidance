"""Satellite Collision Avoidance: run everything from the terminal.

    python run.py              analysis in the terminal, then the 3-D interface opens in the browser
    python run.py --all        also analyse every usable CDM event and print a table
    python run.py --no-browser start the server without opening a browser

The browser page is served by this Python program and gets every number from it (http://localhost:8000).
Press Ctrl+C in the terminal to stop.
"""
import json, os, sys, threading, time, webbrowser, socket
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
import numpy as np, pandas as pd

import omm_data, satcat_data, cdm_data, orbit_math as om, quantum as qm

HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
COLL = dict(file="data/collision_2009.csv", sat=24946, threat=22675,            # IRIDIUM 33 (active) and COSMOS 2251 (dead)
            time="2009-02-10 16:56:00", search_min=30)
os.system("")                                                                   # lets Windows terminals show colours
B, G, Y, R, C, X = "\033[1m", "\033[92m", "\033[93m", "\033[91m", "\033[96m", "\033[0m"


def step(n, text): print(f"\n{B}{C}[{n}] {text}{X}"); time.sleep(0.2)
def line(k, v): print(f"    {k:<34}{v}")
def fmt_pc(p): return "not reported" if p is None or p != p else "< 1e-12" if p < 1e-12 else f"{p:.2e}"
def colour(r): return {"HIGH": R, "MEDIUM": Y, "LOW": G, "SAFE": G}.get(r, "") + r + X


# ---------------------------------------------------------------- data
class Data:
    def __init__(self):
        step(1, "Reading the OMM dataset (orbits)")
        cat, info = omm_data.load_omm()
        line("OMM records", f"{info['rows']:,}"); line("still in orbit", f"{info['in_orbit']:,}")
        line("recent elements (< 30 days)", f"{info['recent']:,}"); line("drawn on the globe", f"{info['drawable']:,}")

        step(2, "Reading the SATCAT dataset (type and country)")
        self.sat = satcat_data.load_satcat()
        self.cat = satcat_data.add_type_and_country(cat, self.sat)
        for t, n in self.cat.TYPE.value_counts().items(): line(t.title(), f"{n:,}")
        line("India / US / China / Russia", " / ".join(str(int((self.cat.COUNTRY == c).sum())) for c in ["IND", "US", "PRC", "CIS"]))

        step(3, "Reading the CDM dataset (predicted close approaches)")
        ev, cinfo = cdm_data.load_cdm()
        line("CDM records", f"{cinfo['rows']:,}"); line("events (updates grouped)", cinfo["events"])
        for k in ["HIGH", "MEDIUM", "LOW", "NOT REPORTED"]: line(f"{k.lower()} risk events" if k != "NOT REPORTED" else "events with no Pc", colour(k) + f"  {cinfo['risk'].get(k, 0)}")
        self.all_events, self.risk = ev, cinfo["risk"]
        self.events = cdm_data.usable_events(ev, self.cat)
        line("events we can rebuild", f"{len(self.events)} (payload involved, orbits within 72 h of TCA)")
        self.cache = {}
        self.default = self.pick_default()

    def pick_default(self):
        """Default near miss: a HIGH-risk event that the burn makes safe and whose rebuilt miss is closest to the CDM value."""
        best, gap = None, 1e9
        for i in self.events.index[self.events.RISK == "HIGH"]:
            sc, out, meta = self.scenario(i)
            g = abs(out["ca"]["miss"] * 1000 - meta["cdm_miss_m"])
            if out["mp"]["status"] == "SAFE" and g < gap: best, gap = i, g
        return int(best if best is not None else self.events.index[0])

    # one encounter, analysed and cached
    def scenario(self, key):
        if key in self.cache: return self.cache[key]
        if key == "collision":
            if not os.path.exists(COLL["file"]): return None
            hist = omm_data.load_history(COLL["file"], [COLL["sat"], COLL["threat"]], COLL["time"])
            p, q = hist.loc[COLL["sat"]], hist.loc[COLL["threat"]]
            tca = self.find_tca(p, q, COLL["time"])
            sc = om.encounter(p, q, tca)
            meta = dict(kind="collision", tca=str(tca), p=self.obj(p, COLL["sat"], hist=True), q=self.obj(q, COLL["threat"], hist=True),
                        cdm_miss_m=None, cdm_pc=None, risk=None, year=2009)
        else:
            e = self.events.loc[int(key)]
            pid, qid = (e.SAT_1_ID, e.SAT_2_ID) if e.SAT1_OBJECT_TYPE == "PAYLOAD" else (e.SAT_2_ID, e.SAT_1_ID)
            p, q = self.cat.loc[pid], self.cat.loc[qid]
            sc = om.encounter(p, q, e.TCA)
            meta = dict(kind="near", tca=str(e.TCA), p=self.obj(p, pid), q=self.obj(q, qid), cdm_miss_m=float(e.MIN_RNG),
                        cdm_pc=None if e.PC != e.PC else float(e.PC), risk=e.RISK, cdm_id=str(e.CDM_ID), year=e.TCA.year)
        out = om.analyse(sc)
        self.cache[key] = (sc, out, meta)
        return self.cache[key]

    def obj(self, row, i, hist=False):
        if hist:
            s = self.sat.loc[i]
            return dict(id=int(i), name=row.OBJECT_NAME, type=s.OBJECT_TYPE, country=s.COUNTRY, epoch=str(row.EPOCH)[:19])
        return dict(id=int(i), name=row.OBJECT_NAME, type=row.TYPE, country=row.COUNTRY, epoch=str(row.EPOCH)[:19])

    @staticmethod
    def find_tca(p, q, around):
        """Search +-30 min around the reported time (1 s grid) for the closest approach of the two SGP4 paths."""
        jd0 = omm_data.julian(around); s = np.arange(-COLL["search_min"] * 60, COLL["search_min"] * 60, 1.0)
        r1, _ = omm_data.positions(p, jd0, s); r2, _ = omm_data.positions(q, jd0, s)
        return pd.Timestamp(around) + pd.Timedelta(seconds=float(s[np.argmin(np.linalg.norm(r1 - r2, axis=1))]))


# ---------------------------------------------------------------- terminal report for one encounter
def report(n, title, sc, out, meta):
    ca, mp = out["ca"], out["mp"]
    step(n, title)
    line("satellite (protected)", f"{meta['p']['name']}  #{meta['p']['id']}  ({meta['p']['type'].lower()}, {meta['p']['country']})")
    line("other object", f"{meta['q']['name']}  #{meta['q']['id']}  ({meta['q']['type'].lower()}, {meta['q']['country']})")
    line("time of closest approach (UTC)", str(pd.Timestamp(meta["tca"]) + pd.Timedelta(seconds=ca["t"] - sc["tca0"]))[:21])
    if meta["kind"] == "near":
        line("dataset: miss distance / Pc", f"{meta['cdm_miss_m']:.0f} m / {fmt_pc(meta['cdm_pc'])}   risk {colour(meta['risk'])}")
    else:
        line("historical record", R + "the two satellites collided at about 16:56 UTC" + X)
    print(f"    {Y}gradient descent on |d(t)|^2{X}")
    for k, (tk, f) in enumerate(ca["hist"][:6]):
        line(f"  iteration {k + 1}", f"t = TCA {tk - sc['tca0']:+8.3f} s   distance {np.sqrt(f) * 1000:8.1f} m")
    line("  converged after", f"{len(ca['hist'])} iterations")
    line("closest distance (no burn)", f"{ca['miss'] * 1000:.0f} m at {ca['speed']:.2f} km/s relative speed")
    line("collision probability (our model)", fmt_pc(out["pc"]))
    print(f"    {Y}smallest burn (convex QP, Lagrange multiplier){X}")
    line("  burn time", f"{(sc['tca0'] - mp['tb']) / 60:.0f} min before closest approach")
    line("  burn size", f"{mp['mag']:.3f} m/s  (radial {mp['rtn'][0]:+.3f}, along-track {mp['rtn'][1]:+.3f}, cross {mp['rtn'][2]:+.3f})")
    line("  Lagrange multiplier", f"{mp['lam']:.4f}")
    line("closest distance (with burn)", f"{mp['new']['miss']:.2f} km")
    line("collision probability after burn", fmt_pc(out["pc_after"]))
    line("result", colour(mp["status"]) if mp["status"] != "NOT ENOUGH FUEL" else R + mp["status"] + X)


def table_all(D):
    step("+", "All rebuildable CDM events")
    print(f"    {'satellite':<22}{'other object':<24}{'risk':<8}{'CDM m':>7}{'ours m':>8}{'burn m/s':>10}{'new km':>8}  result")
    for i in D.events.index:
        sc, out, meta = D.scenario(i)
        print(f"    {meta['p']['name'][:21]:<22}{meta['q']['name'][:23]:<24}{meta['risk']:<8}{meta['cdm_miss_m']:>7.0f}"
              f"{out['ca']['miss'] * 1000:>8.0f}{out['mp']['mag']:>10.3f}{out['mp']['new']['miss']:>8.2f}  {out['mp']['status']}")


# ---------------------------------------------------------------- JSON for the browser
R5 = lambda a, d=4: np.round(np.asarray(a), d).ravel().tolist()


def api_init(D):
    c = D.cat.reset_index(); codes = {t: i for i, t in enumerate(satcat_data.TYPES)}
    countries = c.COUNTRY.value_counts()
    ref = 2461000.5
    el = np.c_[c.MEAN_MOTION, c.ECCENTRICITY, c.INCLINATION, c.RA_OF_ASC_NODE, c.ARG_OF_PERICENTER, c.MEAN_ANOMALY,
               c.EPOCH.map(lambda t: omm_data.julian(t) - ref)]
    sat = D.sat
    frag = sat[sat.OBJECT_NAME.str.startswith(("IRIDIUM 33 DEB", "COSMOS 2251 DEB"), na=False)].index
    first = lambda e: (e.SAT_1_NAME, e.SAT_2_NAME) if e.SAT1_OBJECT_TYPE == "PAYLOAD" else (e.SAT_2_NAME, e.SAT_1_NAME)
    ev = [dict(i=int(i), p=first(e)[0], q=first(e)[1], risk=e.RISK, tca=str(e.TCA)[:16], miss_m=int(e.MIN_RNG),
               pc=None if e.PC != e.PC else float(e.PC)) for i, e in D.events.iterrows()]
    now = omm_data.julian(D.cat.EPOCH.max())
    return dict(ref=ref, now=now, el=R5(el, 6), id=c.NORAD_CAT_ID.tolist(), type=c.TYPE.map(codes).tolist(),
                country=c.COUNTRY.map({k: i for i, k in enumerate(countries.index)}).tolist(),
                countries=[[k, int(n)] for k, n in countries.items()], types=satcat_data.TYPES,
                risk={k: int(D.risk.get(k, 0)) for k in ["HIGH", "MEDIUM", "LOW", "NOT REPORTED"]}, events=ev,
                default=int(D.default), collision=os.path.exists(COLL["file"]), frag=frag.intersection(D.cat.index).tolist(),
                cfg={k: om.CFG[k] for k in ["d_safe", "dv_max", "lead"]})


def api_plan(sc, out):
    mp = out["mp"]
    return dict(tb=mp["tb"], mag=mp["mag"], rtn=mp["rtn"], status=mp["status"], need=mp["need"],
                new_t=mp["new"]["t"], new_miss=mp["new"]["miss"], pc_after=out["pc_after"],
                dR=R5(mp["dR"], 5), dist_burn=R5(np.linalg.norm(mp["Rn"] - sc["Rd"], axis=1), 4))


def api_scenario(D, key):
    got = D.scenario(key)
    if got is None: return {"error": "collision_2009.csv not found in data/"}
    sc, out, meta = got; ca = out["ca"]
    from sgp4.propagation import gstime
    return dict(meta=meta, h=sc["h"], T=float(sc["t"][-1]), tca0=sc["tca0"], jd0=sc["jd0"], gmst0=float(gstime(sc["jd0"])),
                Rs=R5(sc["Rs"], 4), Vs=R5(sc["Vs"], 6), Rd=R5(sc["Rd"], 4), Vd=R5(sc["Vd"], 6),
                ca=dict(t=ca["t"], miss=ca["miss"], speed=ca["speed"], iters=len(ca["hist"])), pc=out["pc"],
                dist=R5(np.linalg.norm(sc["Rs"] - sc["Rd"], axis=1), 4), plan=api_plan(sc, out))


def api_replan(D, key, q):
    got = D.scenario(key); sc, out, meta = got
    cfg = dict(om.CFG, d_safe=float(q["d_safe"]), dv_max=float(q["dv_max"]), lead=float(q["lead"]))
    return api_plan(sc, om.analyse(sc, cfg))


# ---------------------------------------------------------------- quantum (Grover search over 16 fixed burns)
QC, RNG = {}, np.random.default_rng()
def qlabel(c): return f"|{c['k']:04b}> {c['lead']} min before, {c['dir']}"


def api_quantum(D, q):
    key, act = q["key"], q.get("action", "start"); d_safe, dv_max = float(q["d_safe"]), float(q["dv_max"])
    sc, out, meta = D.scenario(key); ck = (key, d_safe, dv_max)
    if ck not in QC:
        cands = qm.candidates(sc, out["ca"], d_safe, dv_max); marked = [c["k"] for c in cands if c["safe"]]
        QC[ck] = (cands, marked, qm.run_steps(marked))
    cands, marked, st = QC[ck]
    pub = [dict(k=c["k"], lead=c["lead"], dir=c["dir"], dv=c["dv"], miss=c["miss"], safe=c["safe"]) for c in cands]
    body = dict(action=act, cands=pub, marked=marked, steps=st["steps"], M=st["M"], p_safe=st["p_safe"], p_formula=st["p_formula"])
    tag = f"    {C}[quantum]{X} "
    if act == "start":
        body["probs"] = st["start"]; print(tag + f"start: 4 qubits in equal superposition, 16 burns, each {100 / 16:.2f}%")
    elif act == "oracle":
        body["probs"], body["signs"] = st["oracle"], st["signs"]
        print(tag + f"oracle marked {len(marked)} safe burns: " + ", ".join(f"|{k:04b}>" for k in marked))
    elif act == "boost":
        body["probs"] = st["final"]
        print(tag + f"after {st['steps']} Grover step(s): chance of a safe burn {100 * len(marked) / 16:.1f}% -> {100 * st['p_safe']:.1f}%"
              f"   (sin^2 formula {100 * st['p_formula']:.1f}%)")
    elif act == "measure":
        p = np.array(st["final"]); k = int(RNG.choice(16, p=p / p.sum())); body.update(probs=st["final"], got=k)
        print(tag + f"measured {qlabel(cands[k])}: " + ("SAFE" if cands[k]["safe"] else "not safe"))
    elif act == "cheapest":
        rounds, best = qm.cheapest(cands, RNG); body.update(probs=st["final"], rounds=rounds, got=None if best is None else best["k"])
        for i, r in enumerate(rounds):
            print(tag + f"round {i + 1}: cheaper than {r['limit']:.3f} m/s -> {len(r['marked'])} marked" +
                  (f", measured |{r['got']:04b}>" if r["got"] is not None else ", none left: stop"))
        if best: print(tag + f"cheapest safe burn: {qlabel(best)}, {best['dv']:.3f} m/s (normal method {out['mp']['mag']:.3f} m/s)")
    return body


def api_qburn(D, q):
    """Fly one of the 16 fixed burns: same output as a normal plan, so the 3-D view and graph can show it."""
    key, k = q["key"], int(q["k"]); sc, out, meta = D.scenario(key)
    c = [c for c in QC[(key, float(q["d_safe"]), float(q["dv_max"]))][0] if c["k"] == k][0]
    dv = c["dv"] * c["u"]; Rn, Vn, dR = om.burn(sc, c["ib"], dv); new = om.closest_approach(sc["t"], Rn, Vn, sc["Rd"], sc["Vd"])
    pa = om.pc(new["d"], new["dv"], out["S"], om.CFG["R"] / 1000)["pc"]
    r, v = sc["Rs"][c["ib"]], sc["Vs"][c["ib"]]; rh = r / np.linalg.norm(r); nh = np.cross(r, v); nh /= np.linalg.norm(nh)
    mp = dict(tb=float(sc["t"][c["ib"]]), mag=c["dv"], rtn=[float(dv @ rh), float(dv @ np.cross(nh, rh)), float(dv @ nh)],
              status="SAFE" if new["miss"] >= float(q["d_safe"]) - 1e-6 else "NOT ENOUGH FUEL", need=c["dv"], new=new, Rn=Rn, dR=dR)
    print(f"    {C}[quantum]{X} flying {qlabel(c)}: {c['dv']:.3f} m/s -> closest {new['miss']:.2f} km")
    return dict(api_plan(sc, dict(mp=mp, pc_after=pa)), quantum=qlabel(c))


# ---------------------------------------------------------------- web server
class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **k): super().__init__(*a, directory=os.path.join(HERE, "web"), **k)
    def log_message(self, *a): pass

    def do_GET(self):
        u = urlparse(self.path); q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path == "/api/init": body = INIT
            elif u.path == "/api/scenario": body = api_scenario(DATA, q.get("key", "0"))
            elif u.path == "/api/plan":
                body = api_replan(DATA, q["key"], q)
                print(f"    {C}[browser]{X} new plan: safe {q['d_safe']} km, max {q['dv_max']} m/s, {q['lead']} min "
                      f"-> burn {body['mag']:.3f} m/s, closest {body['new_miss']:.2f} km, {body['status']}")
            elif u.path == "/api/quantum": body = api_quantum(DATA, q)
            elif u.path == "/api/qburn": body = api_qburn(DATA, q)
            else: return super().do_GET()
            data = json.dumps(body, separators=(",", ":")).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError): pass


def free_port(p=8000):
    for port in range(p, p + 20):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) != 0: return port
    raise RuntimeError("no free port")


if __name__ == "__main__":
    print(f"{B}SATELLITE COLLISION AVOIDANCE{X}   (real Space-Track data: OMM, SATCAT, CDM)")
    DATA = Data()
    report(4, "Near miss from the CDM dataset", *DATA.scenario(DATA.default))
    if os.path.exists(COLL["file"]):
        report(5, "Real collision: IRIDIUM 33 and COSMOS 2251, 10 Feb 2009", *DATA.scenario("collision"))
    else:
        step(5, "Real collision 2009"); line("data/collision_2009.csv", R + "not found (see README)" + X)
    if "--all" in sys.argv: table_all(DATA)
    step(6, "Preparing the 3-D interface")
    INIT = api_init(DATA); line("objects sent to the globe", f"{len(INIT['id']):,}")
    port = free_port(); url = f"http://localhost:{port}"
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"\n{G}{B}Server running at {url}{X}   (press Ctrl+C to stop)")
    if "--no-browser" not in sys.argv: threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try: srv.serve_forever()
    except KeyboardInterrupt: print("\nStopped."); srv.server_close()
