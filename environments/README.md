# Environments

The toy example (`toy_example.py`), reporting (`worldrep report`), and unit tests require Python 3.10+ with `numpy`, `PyYAML`, and `torch` (`pip install -e .`).

Full Linux + CUDA 12.8 training environments:

| Specification | Python | Purpose |
| --- | --- | --- |
| `internal.txt` | 3.10 | Controlled visual-world experiments |
| `external.txt` | 3.12 | Text pretraining, post-training, mapping, and captioning |
| `embedding.txt` | 3.12 | Qwen3-8B (Emb.) feature extraction |
| `upstream.txt` | 3.12 | Upstream commits for `prh-proof`, `stable-pretraining`, and `unpaired-rosetta` |

Install `upstream.txt` with `--no-deps` after installing `external.txt` (or `embedding.txt`), then install this package in editable mode (`pip install --no-deps -e .`).
