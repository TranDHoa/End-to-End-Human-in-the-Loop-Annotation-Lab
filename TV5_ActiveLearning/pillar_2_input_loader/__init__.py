"""Pillar 2 - input intake and normalisation.

Responsibility: read whatever the upstream stages produced and convert it into
the stable internal representation used by the core (Pillar 3).

Because stages 1-4 are not finished yet, this pillar is intentionally
**tolerant and swappable**:

* an *adapter* layer maps a concrete upstream layout to a common structure;
* adapters are selected by the ``adapter`` field of ``datasets.yaml``;
* a new upstream layout therefore needs a new adapter, not a change in the
  core.

Current adapters
----------------
``manifest_csv``  production layout of this repository:
                  ``dataset/metadata/data_manifest.csv`` (17 columns) plus
                  ``dataset/metadata/split.json``.
``generic_csv``   any dataset with ``image_id,path[,group_id][,scene,...]``.
``coco``          COCO-style ``instances_*.json``.
"""
from .loader import CandidatePool, InputBundle, load_pool, validate_pool
from .adapters import ADAPTERS, get_adapter

__all__ = ["ADAPTERS", "CandidatePool", "InputBundle", "get_adapter", "load_pool", "validate_pool"]
