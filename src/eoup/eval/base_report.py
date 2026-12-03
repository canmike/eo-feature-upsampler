"""Methods and tasks of the TerraMind-base report (Part 2c, docs/PART2C_PLAN.md; Part 2d datasets, D52), shared by
``scripts/base_report_summary.py`` (tables) and ``scripts/base_report_figures.py``."""

from __future__ import annotations

from eoup.paths import RESULTS_ROOT

OUT = RESULTS_ROOT / "base_report"
OURS, DECODER_OURS = "ours_C_base", "upernet_ours"

# method -> (label, validation step); test steps are 2.9 (segmentation) / 2.10 (regression), 2.11 for the control
METHODS = {
    "nearest": ("No upsampling (nearest)", "1.4"),
    "bilinear": ("Bilinear", "1.4"),
    "guided_filter": ("Guided filter", "1.11"),
    "jbu": ("Joint bilateral upsampling", "1.11"),
    "anyup_paper": ("AnyUp (paper weights)", "1.10"),
    "anyup_multi": ("AnyUp (multi-backbone weights)", "1.10"),
    "naf": ("NAF", "1.13"),
    "ua": ("Upsample Anything", "1.13"),
    "jafar": ("JAFAR (trained for TerraMind-base)", "2.7"),
    "featup": ("FeatUp (trained for TerraMind-base)", "2.7"),
    "uplift": ("UPLiFT (trained for TerraMind-base)", "2.7"),
    "rawcat_linear": ("Raw-band concat, linear head", "1.12"),
    "rawcat_conv": ("Raw-band concat, conv head", "1.12"),
    OURS: ("Ours (C_base), linear head", "2b.C"),
    f"{OURS}_ctrl": ("Ours, another chip's guidance", "2b.C"),   # validation: Part 2d tasks only
    "upernet": ("UPerNet", "2.12"),
    "upernet_raw": ("UPerNet + raw bands", "2.12"),
    DECODER_OURS: ("UPerNet + ours", "2.12"),
}
ORACLES = {"oracle_nearest": "Perfect patch labels, nearest", "oracle_bilinear": "Perfect patch labels, bilinear"}
SUBSETS = [("sen1floods11", "S2"), ("sen1floods11", "S1+S2"), ("sen1floods11", "S1"), ("mados", "S2"),
           ("hlsburnscars", "S2"), ("cashew", "S2"), ("sacrop", "S2"), ("ai4smallfarms", "S2"),
           ("biomassters", "S2"), ("biomassters", "S1+S2"), ("biomassters", "S1"),
           # Part 2d (D52): GEO-Bench-2
           ("fotw", "S2"), ("kurosiwo", "S1"), ("cloudsen12", "S2"), ("pastis", "S2")]



def label(method: str) -> str:
    return METHODS[method][0] if method in METHODS else ORACLES[method]
