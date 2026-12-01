"""Download (or read from cache) the Yu et al. 2018 catalog and describe it.

Run:  python scripts/fetch_catalog.py            (uses the cached CSV if present)
      python scripts/fetch_catalog.py --refresh  (downloads again from VizieR)

The point of this script is the project rule "never invent column names":
it prints the real column names, so the code can be checked against them.
"""

from __future__ import annotations

import argparse

from starpulse.constants import NUMAX_MAX, NUMAX_MIN
from starpulse.data_kepler import (
    CATALOG_DIR,
    YU2018_COLUMN_MAP,
    YU2018_TABLE,
    load_yu2018_catalog,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="download again")
    args = parser.parse_args()

    catalog = load_yu2018_catalog(refresh=args.refresh, verbose=True)

    print(f"\nVizieR table: {YU2018_TABLE}")
    print(f"Cached at:    {CATALOG_DIR / 'yu2018_giants_raw.csv'}")
    print(f"Stars:        {len(catalog)}")

    print("\nHow the VizieR columns were renamed:")
    for vizier_name, our_name in YU2018_COLUMN_MAP.items():
        print(f"  {vizier_name:10s} -> {our_name}")

    print("\nSummary of the main columns:")
    main_columns = ["numax", "numax_err", "dnu", "dnu_err", "teff", "mass_nocor", "radius_nocor"]
    print(catalog[main_columns].describe().round(3).to_string())

    in_range = (catalog["numax"] >= NUMAX_MIN) & (catalog["numax"] < NUMAX_MAX)
    print(f"\nStars with {NUMAX_MIN:g} <= numax < {NUMAX_MAX:g} uHz: {int(in_range.sum())}")

    relative_numax_err = (catalog["numax_err"] / catalog["numax"]).median()
    relative_dnu_err = (catalog["dnu_err"] / catalog["dnu"]).median()
    print(f"Median quoted uncertainty: numax {100 * relative_numax_err:.2f}%, "
          f"dnu {100 * relative_dnu_err:.2f}%")
    print("(The labels are not perfect: never claim precision better than this.)")


if __name__ == "__main__":
    main()
