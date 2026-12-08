"""Pillar 3 - the core of Module 5 (Active Learning).

The core is deliberately dataset agnostic and theory driven:

* ``inference``  - detector backends that keep the full class-probability vector;
* ``scoring``    - independent, auditable per-image signals;
* ``artifacts``  - the output contract of Module 5;
* ``reporting``  - the human readable justification;
* ``pipeline``   - the orchestration of one round.
"""
from .pipeline import run_round

__all__ = ["run_round"]
