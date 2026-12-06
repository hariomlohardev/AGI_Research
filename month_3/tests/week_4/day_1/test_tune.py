"""Placeholder gate for the student-owned Day 23 tune notebook.

The mirror is a review copy, not an importable library: all real checks are
written by the student inside the notebook. This only guards that the synced
mirror exists and parses as valid Python.
"""
import ast
from pathlib import Path


def test_tune_mirror_exists_and_parses():
    mirror = Path(__file__).resolve().parents[3] / "src" / "month3" / "week_4" / "day_1" / "tune.py"
    assert mirror.exists(), f"missing synced mirror: {mirror}"
    ast.parse(mirror.read_text(encoding="utf-8"))
