"""
Make a small, shareable copy of a training checkpoint: network weights only.

    python tools/export_weights.py path/to/best_loss.pt geocell_rgc_weights.pt

A training checkpoint also holds the optimizer state (about three times the size) and settings that can
contain local paths. The scripts in this repository read only the "model" entry.
"""
import sys

import torch

source, target = sys.argv[1], sys.argv[2]
state = torch.load(source, map_location="cpu", weights_only=False)
torch.save({"model": state["model"]}, target)
print("wrote", target)
