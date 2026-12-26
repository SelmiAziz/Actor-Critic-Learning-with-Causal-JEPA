"""Load the pretrained Causal-JEPA world model."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

from diagnostics.audit_cjepa_ckpt import (
    add_cjepa_paths,
    patch_unpickled_hf_configs,
)

add_cjepa_paths(ROOT / "third_party/cjepa")

import stable_worldmodel as swm
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"

model = swm.policy.AutoCostModel(
    "pusht_videosaur_1_epoch_30",
    str(ROOT / "checkpoints"),
)

patch_unpickled_hf_configs(model)

model = model.to(device).eval()
model.requires_grad_(False)

print(f"World model ready: {type(model).__name__}")
print(f"Device: {device}")
