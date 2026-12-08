"""TV5 Module 5 - Active Learning / Hard Case Mining.

The module is organised in four pillars, each with its own responsibility:

``pillar_0_entrypoint``    receive the run request from the pipeline/app
``pillar_1_input_factory``  synthesise the upstream inputs (test double)
``pillar_2_input_loader``   read + normalise the upstream inputs
``pillar_3_core``           the actual hard case mining

``shared`` holds the types and helpers used across pillars.

Source vs runtime
-----------------
Everything inside this package is **source** and is committed. Everything
produced while a round runs lives in ``TV5_ActiveLearning_TMP/`` (a sibling
directory) and is **never** committed - see ``shared/paths.py`` for the single
source of truth about locations.
"""
__version__ = "0.1.0"

__all__ = ["__version__"]
