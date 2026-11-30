"""EOUP_ENCODER (Part 2b package C): base keeps its caches, run ids and heads apart from tiny's."""

import os
import subprocess
import sys

CODE = """
from eoup.data.cache import PART1_CACHE
from eoup.encoders.terramind import ENCODER_NAME, RUN_SUFFIX
from eoup.eval.head_runs import heads_path
print(PART1_CACHE.name, ENCODER_NAME, repr(RUN_SUFFIX), heads_path('mados', 'S2', 'bilinear').name)
"""


def run(encoder: str | None) -> str:
    env = {k: v for k, v in os.environ.items() if k not in ("EOUP_ENCODER", "EOUP_PART1_CACHE")}
    if encoder:
        env["EOUP_ENCODER"] = encoder
    return subprocess.run([sys.executable, "-c", CODE], env=env, capture_output=True, text=True, check=True).stdout.split()


def test_tiny_paths_unchanged():
    assert run(None) == ["part1", "terramind_tiny", "''", "mados_S2_bilinear.pt"]


def test_base_paths_separate():
    assert run("base") == ["part1_base", "terramind_base", "'_base'", "mados_S2_bilinear_base.pt"]


def test_compare_pattern_excludes_other_encoder(tmp_path):
    code = """
import re
from eoup.encoders.terramind import RUN_SUFFIX
pat = re.compile(rf"^step_[\\d_]+_bilinear_mados_S2_s\\d+{RUN_SUFFIX}$")
print(bool(pat.match("step_1_4_bilinear_mados_S2_s0")), bool(pat.match("step_1_4_bilinear_mados_S2_s0_base")))
"""
    for enc, expected in ((None, "True False"), ("base", "False True")):
        env = {k: v for k, v in os.environ.items() if k != "EOUP_ENCODER"}
        if enc:
            env["EOUP_ENCODER"] = enc
        out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout.strip()
        assert out == expected
