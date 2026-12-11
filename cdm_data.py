"""CDM dataset (Space-Track public conjunction data messages): predicted close approaches.

What we take from it: both object names and IDs, time of closest approach (TCA), predicted miss
distance and collision probability Pc. One event gets several CDM updates; we keep the newest.
Risk label from the dataset Pc:  HIGH if Pc >= 1e-3,  MEDIUM if Pc >= 1e-4,  LOW otherwise.

Run on its own:  python cdm_data.py
"""
import numpy as np, pandas as pd

HIGH, MEDIUM = 1e-3, 1e-4               # project thresholds on Pc


def risk(pc):
    if pc is None or pc != pc:
        return "NOT REPORTED"
    return "HIGH" if pc >= HIGH else "MEDIUM" if pc >= MEDIUM else "LOW"


def load_cdm(path="data/cdm.csv"):
    c = pd.read_csv(path)
    rows = len(c)
    c["TCA"], c["CREATED"] = pd.to_datetime(c.TCA), pd.to_datetime(c.CREATED)
    a, b = c[["SAT_1_ID", "SAT_2_ID"]].min(axis=1), c[["SAT_1_ID", "SAT_2_ID"]].max(axis=1)
    c["KEY"] = a.astype(str) + "-" + b.astype(str) + "@" + c.TCA.dt.round("2min").astype(str)   # same pair, same pass
    updates = c.groupby("KEY").size()
    ev = c.sort_values("CREATED").groupby("KEY").tail(1).copy()                                  # newest CDM per event
    ev["UPDATES"] = ev.KEY.map(updates)
    ev["RISK"] = ev.PC.map(risk)
    ev = ev.sort_values("PC", ascending=False).reset_index(drop=True)
    return ev, {"rows": rows, "events": len(ev), "risk": ev.RISK.value_counts().to_dict()}


def usable_events(ev, cat, max_gap_h=72):
    """Events we can rebuild: a payload is involved, both objects are in the catalogue,
    and both element sets are within 72 h of the TCA (older elements are too inaccurate)."""
    in_cat = ev.SAT_1_ID.isin(cat.index) & ev.SAT_2_ID.isin(cat.index)
    payload = (ev.SAT1_OBJECT_TYPE == "PAYLOAD") | (ev.SAT2_OBJECT_TYPE == "PAYLOAD")
    gap = lambda col: (ev.TCA - ev[col].map(cat.EPOCH)).abs().dt.total_seconds() / 3600
    ok = in_cat & payload & (np.maximum(gap("SAT_1_ID"), gap("SAT_2_ID")) <= max_gap_h)
    return ev[ok].reset_index(drop=True)


if __name__ == "__main__":
    ev, info = load_cdm()
    print("CDM records:", f"{info['rows']:,}", "  events after grouping updates:", info["events"])
    print("Risk from the dataset Pc:", info["risk"])
    print("\nTop 10 events by Pc:")
    show = ev[["SAT_1_NAME", "SAT_2_NAME", "TCA", "MIN_RNG", "PC", "RISK"]].head(10).copy()
    show.columns = ["object 1", "object 2", "TCA (UTC)", "miss (m)", "Pc", "risk"]
    print(show.to_string())
