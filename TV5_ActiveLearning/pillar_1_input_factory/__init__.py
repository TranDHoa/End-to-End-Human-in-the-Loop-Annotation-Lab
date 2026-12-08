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

Important
---------
One round of the M50 loop has several stages, and **TV5 always comes last**:

    TV1 split -> TV2 pre-label -> TV3 human labelling & QC -> TV4 training
    -> [TV5: score the whole pool with the model TV4 just produced,
         find the hard cases, hand them over as the next round]

This holds for the very first round as well: TV4 still trains and produces a
model, and TV5 still uses that model to score the pool.

Module 5 therefore scores the pool with the **checkpoint that TV4 trained in
the same round**. The TV2 pre-label file is deliberately *not* a scoring input:

* TV2 pre-labels only the batch being processed, so that humans can correct
  it. TV5 has to rank the *whole pool* - images that were never labelled.
* A pre-label is the output of an *older* model, so scoring with it would
  measure the difficulty for the wrong model.
* Images the pre-label already gets right would score low and would never be
  selected, so the Active Learning loop would stop making progress.

The mock therefore writes a pre-label file only so that the "TV2 already ran"
situation is represented. It is never read by the production code path; the
invariant is pinned by
``tests/test_module5.py::TestArchitectureInvariants``.
"""
