"""Download the PANGAEA datasets used in Part 1 into data/<name>/.

Runs on the login node (compute nodes have no internet). BioMassters is handled by
scripts/extract_biomassters.py because it has no PANGAEA downloader.

    python scripts/download_datasets.py sen1floods11 mados hlsburnscars ai4smallfarms
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
from pathlib import Path
from types import SimpleNamespace

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data"
PANGAEA_CONFIGS = PROJECT_ROOT / "third_party" / "pangaea-bench" / "configs" / "dataset"

# Only the hand-labelled Sen1Floods11 subset is used by PANGAEA; the full bucket also
# holds the weakly labelled data (far more files), so we filter by prefix.
SEN1FLOODS11_PREFIXES = (
    "v1.1/splits/flood_handlabeled/",
    "v1.1/Sen1Floods11_Metadata.geojson",
    "v1.1/data/flood_events/HandLabeled/S1Hand/",
    "v1.1/data/flood_events/HandLabeled/S2Hand/",
    "v1.1/data/flood_events/HandLabeled/LabelHand/",
)


def download_sen1floods11(root: Path) -> None:
    """Download the hand-labelled Sen1Floods11 subset from the public GCS bucket."""
    from google.cloud.storage import Client

    bucket = Client.create_anonymous_client().bucket("sen1floods11")
    blobs = [
        b
        for prefix in SEN1FLOODS11_PREFIXES
        for b in bucket.list_blobs(prefix=prefix)
        if not b.name.endswith("/")
    ]
    print(f"sen1floods11: {len(blobs)} files")

    def fetch(blob) -> None:
        target = root / blob.name
        if target.exists() and target.stat().st_size == blob.size:
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        blob.download_to_filename(target)

    with cf.ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(fetch, blobs))


def download_with_pangaea(name: str, root: Path) -> None:
    """Call PANGAEA's own (static) download method with our target directory."""
    from pangaea.datasets.ai4smallfarms import AI4SmallFarms
    from pangaea.datasets.hlsburnscars import HLSBurnScars
    from pangaea.datasets.mados import MADOS

    cls = {"mados": MADOS, "hlsburnscars": HLSBurnScars, "ai4smallfarms": AI4SmallFarms}[name]
    cfg = yaml.safe_load((PANGAEA_CONFIGS / f"{name}.yaml").read_text())
    cls.download(SimpleNamespace(root_path=str(root), download_url=cfg["download_url"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "datasets", nargs="+", choices=["sen1floods11", "mados", "hlsburnscars", "ai4smallfarms"]
    )
    args = parser.parse_args()
    for name in args.datasets:
        root = DATA_ROOT / name
        print(f"== {name} -> {root}")
        if name == "sen1floods11":
            download_sen1floods11(root)
        else:
            download_with_pangaea(name, root)
        n_files = sum(1 for p in root.rglob("*") if p.is_file())
        print(f"== {name}: {n_files} files")


if __name__ == "__main__":
    main()
