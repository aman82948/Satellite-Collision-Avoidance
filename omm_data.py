"""OMM dataset (Space-Track GP elements): the orbit of every object.

What we take from it: name, NORAD ID, epoch, mean orbital elements and the two TLE lines.
SGP4 turns the TLE lines into position and velocity at any time.
The same reader also loads the 2009 history file (gp_history has the same columns).

Run on its own:  python omm_data.py
"""
import numpy as np, pandas as pd
from sgp4.api import Satrec, jday

COLS = ["NORAD_CAT_ID", "OBJECT_NAME", "OBJECT_TYPE", "COUNTRY_CODE", "EPOCH", "MEAN_MOTION", "ECCENTRICITY",
        "INCLINATION", "RA_OF_ASC_NODE", "ARG_OF_PERICENTER", "MEAN_ANOMALY", "DECAY_DATE", "TLE_LINE1", "TLE_LINE2"]


def load_omm(path="data/omm.csv", max_age_days=30):
    """Clean catalogue: one record per object (the newest), objects still in orbit, elements less than 30 days old."""
    o = pd.read_csv(path, usecols=COLS, low_memory=False)
    o["EPOCH"] = pd.to_datetime(o.EPOCH)
    info = {"rows": len(o)}
    o = o.sort_values("EPOCH").drop_duplicates("NORAD_CAT_ID", keep="last");  info["objects"] = len(o)
    o = o[o.DECAY_DATE.isna()];                                                info["in_orbit"] = len(o)
    o = o[o.EPOCH >= o.EPOCH.max() - pd.Timedelta(days=max_age_days)];         info["recent"] = len(o)
    o = o[(o.MEAN_MOTION > 0.9) & (o.ECCENTRICITY < 0.95)]                     # closed orbits that can be drawn
    info["drawable"] = len(o)
    return o.set_index("NORAD_CAT_ID"), info


def load_history(path, norad_ids, before):
    """For a past event: the last element set of each object with epoch before the given time."""
    h = pd.read_csv(path, low_memory=False)
    h["EPOCH"] = pd.to_datetime(h.EPOCH)
    h = h[h.NORAD_CAT_ID.isin(norad_ids) & (h.EPOCH <= pd.Timestamp(before))]
    return h.sort_values("EPOCH").drop_duplicates("NORAD_CAT_ID", keep="last").set_index("NORAD_CAT_ID")


def julian(t):
    t = pd.Timestamp(t)
    return sum(jday(t.year, t.month, t.day, t.hour, t.minute, t.second + t.microsecond / 1e6))


def satrec(row):
    return Satrec.twoline2rv(row.TLE_LINE1, row.TLE_LINE2)


def positions(row, jd0, seconds):
    """SGP4 positions and velocities (km, km/s, TEME frame) at jd0 + seconds."""
    tt = jd0 + np.asarray(seconds) / 86400.0
    J, F = np.floor(tt), tt - np.floor(tt)
    err, r, v = satrec(row).sgp4_array(J, F)
    if err.any():
        raise ValueError(f"SGP4 error for {row.OBJECT_NAME}")
    return r, v


if __name__ == "__main__":
    cat, info = load_omm()
    print("OMM records:          ", f"{info['rows']:,}")
    print("Objects (newest only):", f"{info['objects']:,}")
    print("Still in orbit:       ", f"{info['in_orbit']:,}")
    print("Elements < 30 days:   ", f"{info['recent']:,}")
    print("Drawn on the globe:   ", f"{info['drawable']:,}")
    print("\nSample:")
    print(cat[["OBJECT_NAME", "EPOCH", "INCLINATION", "MEAN_MOTION"]].head(8).to_string())
    r, v = positions(cat.iloc[0], julian(cat.iloc[0].EPOCH), [0, 60])
    print(f"\n{cat.iloc[0].OBJECT_NAME} position at epoch (km):", np.round(r[0], 1), " speed (km/s):", round(float(np.linalg.norm(v[0])), 3))
