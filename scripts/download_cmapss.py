"""Download the NASA C-MAPSS Turbofan Engine Degradation Simulation Data Set.

Usage:
    python scripts/download_cmapss.py          # FD001 only (all the project uses)
    python scripts/download_cmapss.py --all    # also FD002-FD004

Source is NASA's Prognostics Center of Excellence data repository. If that is
unreachable, download "6. Turbofan Engine Degradation Simulation Data Set.zip"
manually from
https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/
and extract the inner `CMAPSSData.zip` into `data/raw/cmapss/`.

Each subset is three files: train_FD00x.txt, test_FD00x.txt, RUL_FD00x.txt.
Notebook 07, the backend RUL model and the sensor simulator only use FD001
(100 train / 100 test engines, single operating condition, one fault mode),
so FD001 is the only subset that is required -- and the only one committed to
the repo. The others are optional and git-ignored.
"""

import argparse
import io
import sys
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.paths import CMAPSS_RAW  # noqa: E402

ZIP_URL = (
    "https://phm-datasets.s3.amazonaws.com/NASA/"
    "6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip"
)

REQUIRED_SUBSETS = ["FD001"]
OPTIONAL_SUBSETS = ["FD002", "FD003", "FD004"]

# Engine counts per subset, as (train, test). NASA's readme.txt says 248 train
# engines for FD004; the actual data file has 249 -- the file is authoritative.
EXPECTED_ENGINES = {
    "FD001": (100, 100),
    "FD002": (260, 259),
    "FD003": (100, 100),
    "FD004": (249, 248),
}


def subset_files(subset: str) -> list[Path]:
    return [CMAPSS_RAW / f"{kind}_{subset}.txt" for kind in ("train", "test", "RUL")]


def is_present(subset: str) -> bool:
    return all(p.exists() for p in subset_files(subset))


def verify_subset(subset: str) -> bool:
    """Check one subset's three files match the published dataset."""
    train_path, test_path, rul_path = subset_files(subset)
    missing = [p.name for p in (train_path, test_path, rul_path) if not p.exists()]
    if missing:
        print(f"  {subset}: MISSING {', '.join(missing)}")
        return False

    want_train, want_test = EXPECTED_ENGINES[subset]
    n_train = pd.read_csv(train_path, sep=r"\s+", header=None)[0].nunique()
    n_test = pd.read_csv(test_path, sep=r"\s+", header=None)[0].nunique()
    n_rul = len(pd.read_csv(rul_path, sep=r"\s+", header=None))

    ok = n_train == want_train and n_test == want_test and n_rul == want_test
    print(
        f"  {subset}: {n_train} train / {n_test} test engines, {n_rul} RUL rows "
        f"(expected {want_train} / {want_test} / {want_test})  {'ok' if ok else 'MISMATCH'}"
    )
    return ok


def verify(subsets: list[str]) -> bool:
    results = [verify_subset(s) for s in subsets]
    return all(results)


def download(subsets: list[str]) -> None:
    """Fetch the NASA archive and extract only the requested subsets."""
    import urllib.request

    print(f"Downloading from {ZIP_URL}")
    with urllib.request.urlopen(ZIP_URL, timeout=120) as r:
        outer_bytes = r.read()
    with zipfile.ZipFile(io.BytesIO(outer_bytes)) as outer:
        inner_name = next(n for n in outer.namelist() if n.endswith("CMAPSSData.zip"))
        inner_bytes = outer.read(inner_name)

    wanted = {p.name for s in subsets for p in subset_files(s)}
    CMAPSS_RAW.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(inner_bytes)) as inner:
        for name in inner.namelist():
            filename = Path(name).name
            if filename in wanted or filename == "readme.txt":
                (CMAPSS_RAW / filename).write_bytes(inner.read(name))
    print(f"Saved to {CMAPSS_RAW}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--all", action="store_true", help="also fetch the optional FD002-FD004 subsets"
    )
    args = parser.parse_args(argv)

    subsets = REQUIRED_SUBSETS + (OPTIONAL_SUBSETS if args.all else [])
    missing = [s for s in subsets if not is_present(s)]

    if missing:
        try:
            download(missing)
        except Exception as exc:  # noqa: BLE001
            print(f"\nDownload failed: {exc}")
            print(f"Download manually and extract into: {CMAPSS_RAW}")
            return 1
    else:
        print(f"Found data in {CMAPSS_RAW}")

    ok = verify(subsets)

    # Optional subsets that happen to be present are reported, never required.
    extra = [s for s in OPTIONAL_SUBSETS if s not in subsets and is_present(s)]
    if extra:
        print("Optional subsets also present (not required):")
        verify(extra)

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
