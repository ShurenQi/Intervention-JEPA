# Environments

For the **Quickstart demo** (`examples/minimal_intervention_jepa.py`) and **reporting** (`worldrep report`), any Python 3.10+ environment with `numpy` and `torch` suffices (`pip install -e .`).

For full paper reproduction on Linux + CUDA 12.8, install the pinned specifications below:

| Specification | Python | Purpose |
| --- | --- | --- |
| `internal.txt` | 3.10 | Controlled visual-world experiments (Tables 2, 3, 5, 6; Fig. 6) |
| `external.txt` | 3.12 | Text pretraining, Intervention JEPA post-training, unpaired mapping, Flickr30k & captioning (Tables 7–9; Fig. 13) |
| `embedding.txt` | 3.12 | Optional `Qwen3-8B (Emb.)` baseline feature extraction (Transformers 5.12 / Sentence-Transformers 5.7) |
| `upstream.txt` | 3.12 | Exact pinned Git commits for `prh-proof`, `stable-pretraining`, and `unpaired-rosetta` |

Install `upstream.txt` with `--no-deps` after installing `external.txt` (or `embedding.txt`), then install this package in editable mode (`pip install --no-deps -e .`).
