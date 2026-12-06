#!/usr/bin/env python3
"""judgemeter — prove the grader before trusting the number.

A minimal, dependency-free harness that calibrates an LLM-as-a-judge against
held-out human labels, slices agreement by category, probes known judge biases
(verbosity within each human-label stratum, and pairwise position swap),
evaluates per-criterion agreement against a human-human ceiling, compares
calibration runs for regressions, tracks cost per verdict, and emits markdown
and JSON calibration reports.

Usage:
  python3 make_sample.py
  python3 judgemeter.py --data data/sample.csv --judge mock --out out
  python3 judgemeter.py --mode criterion --rewrite --out out
  python3 judgemeter.py --mode swap --out out
  python3 judgemeter.py --mode diff --baseline out/a.json --candidate out/b.json --out out
"""
from __future__ import annotations

import sys

import judgemeter_core as _core
from judgemeter_core import *  # noqa: F401,F403

__all__ = list(_core.__all__)

if __name__ == "__main__":
    sys.exit(_core.main())
