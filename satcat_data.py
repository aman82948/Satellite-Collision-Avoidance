"""SATCAT dataset (Space-Track satellite catalogue): what each object is.

What we take from it: object type (payload, debris, rocket body, unknown) and the owner country,
joined to the OMM orbits by NORAD ID.

Run on its own:  python satcat_data.py
"""
import pandas as pd

TYPES = ["PAYLOAD", "DEBRIS", "ROCKET BODY", "UNKNOWN"]


def load_satcat(path="data/satcat.csv"):
    s = pd.read_csv(path, usecols=["NORAD_CAT_ID", "OBJECT_TYPE", "COUNTRY", "OBJECT_NAME", "DECAY"], low_memory=False)
    s["OBJECT_TYPE"] = s.OBJECT_TYPE.replace({"TBA": "UNKNOWN"}).fillna("UNKNOWN")
    return s.set_index("NORAD_CAT_ID")


def add_type_and_country(cat, sat):
    """Join by NORAD ID. If SATCAT has no entry, fall back to the OMM's own type and country fields."""
    c = cat.join(sat[["OBJECT_TYPE", "COUNTRY"]].rename(columns={"OBJECT_TYPE": "TYPE"}), how="left")
    c["TYPE"] = c.TYPE.fillna(c.OBJECT_TYPE).replace({"TBA": "UNKNOWN"}).fillna("UNKNOWN")
    c.loc[~c.TYPE.isin(TYPES), "TYPE"] = "UNKNOWN"
    c["COUNTRY"] = c.COUNTRY.fillna(c.COUNTRY_CODE).fillna("UNKNOWN")
    return c


if __name__ == "__main__":
    import omm_data
    sat = load_satcat()
    print("SATCAT records:", f"{len(sat):,}")
    cat = add_type_and_country(omm_data.load_omm()[0], sat)
    print("\nObjects in orbit by type:")
    print(cat.TYPE.value_counts().to_string())
    print("\nTop 10 countries:")
    print(cat.COUNTRY.value_counts().head(10).to_string())
    print("\nIndia (IND) objects in orbit:", int((cat.COUNTRY == "IND").sum()))
