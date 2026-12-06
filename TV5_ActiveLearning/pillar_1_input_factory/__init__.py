"""Pillar 1 - input factory (test double for the upstream TV1/TV2/TV3/TV4 stages).

The real inputs of Module 5 come from the other members:

* TV1 - ``dataset/metadata/data_manifest.csv`` + ``dataset/metadata/split.json``
* TV2 - pre-labelled predictions (``artifacts/prelabel/round_N``)
* TV3 - QC-reviewed YOLO labels for the seed round
* TV4 - trained checkpoints (``artifacts/models/round_N``)

Those stages are not finished yet, so this pillar **synthesises** a realistic
input set: a manifest, a split descriptor, images, optional checkpoints and a
pre-label file. It exists purely so that Pillar 3 can be exercised end to end
while the upstream code is being written.

When the real upstream artefacts become available this pillar becomes a
no-op: Pillar 2 loads the genuine files directly.
"""
from .factory import MockDatasetSpec, ensure_mock_inputs, generate_mock_dataset

__all__ = ["MockDatasetSpec", "ensure_mock_inputs", "generate_mock_dataset"]
