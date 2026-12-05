# Local six-class verification

Executed `python -m compileall -q scripts tests`, `bash -n scripts/setup_dvc.sh`, `python -m unittest discover -s tests -v` on Linux. All 3 unittest cases passed (10.656 seconds). Synthetic fixture: 42 input files, 40 valid images after one exact duplicate and one corrupt rejection; exact 8/5/5/22 split, deterministic group allocation, audit, hidden seed/pool ground truth, metadata, round 0/1, invalid selections and changed image rejection. Tests include valid pedestrian ID 5 and invalid ID 6. pHash grouping tested against brute force.

Not tested: real BDD100K files/counts/throughput, external downloads, Windows PowerShell execution, DVC CLI integration (not installed here), or disk transfer. Setup script syntax checked for Bash only. Run on your machine before handing off. No measured results for actual 80k dataset are provided.
