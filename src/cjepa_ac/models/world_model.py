"""Pretrained Causal-JEPA world model integration."""

import hashlib
import os
from pathlib import Path

import stable_worldmodel as swm
import torch

POLICY_NAME = "pusht_videosaur_1_epoch_30"


def resolve_device(device="auto"):
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")

    return device



def repair_hf_models(model):
    import torch
    from transformers import PreTrainedModel

    repaired = 0

    for name, child in list(model.named_children()):
        if isinstance(child, PreTrainedModel):
            config = child.config

            fields = {
                k: v for k, v in vars(config).items()
                if not k.startswith("_")
            }

            # Compatibility with Transformers 4.49.
            legacy_dtype = fields.pop("dtype", None)

            if fields.get("torch_dtype") is None:
                fields["torch_dtype"] = legacy_dtype

            for key, value in fields.items():
                if isinstance(value, torch.dtype):
                    fields[key] = str(value).removeprefix("torch.")

            fresh_config = type(config)(**fields)
            fresh_model = type(child)(fresh_config)

            parameter = next(child.parameters(), None)

            if parameter is not None:
                fresh_model.to(
                    device=parameter.device,
                    dtype=parameter.dtype,
                )

            fresh_model.load_state_dict(
                child.state_dict(),
                strict=True,
            )

            fresh_model.eval()
            setattr(model, name, fresh_model)
            repaired += 1
        else:
            repaired += repair_hf_models(child)

    return repaired



def load_world_model(
    cache_dir="checkpoints",
    device="auto",
    trust_checkpoint=False,
):
    """Load the original pretrained model and freeze its parameters."""

    cache_dir = Path(cache_dir).resolve()
    checkpoint = cache_dir / f"{POLICY_NAME}_object.ckpt"

    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    checksum = Path("configs/checkpoint.sha256")

    if checksum.is_file():
        expected = checksum.read_text().split()[0]

        with checkpoint.open("rb") as file:
            actual = hashlib.file_digest(file, "sha256").hexdigest()

        if actual != expected:
            raise RuntimeError("Checkpoint checksum mismatch")

    if not trust_checkpoint:
        raise ValueError(
            "Loading this legacy checkpoint requires explicit trust."
        )

    device = resolve_device(device)
    os.environ["STABLEWM_HOME"] = str(cache_dir)

    previous = os.environ.get("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD")
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

    try:
        model = _load_on_cpu(lambda: swm.policy.AutoCostModel(
            POLICY_NAME,
            str(cache_dir),
        ))
    finally:
        if previous is None:
            os.environ.pop("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", None)
        else:
            os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = previous

    repair_hf_models(model)

    model = model.to(device).eval()
    model.requires_grad_(False)

    return model


def _load_on_cpu(loader):
    import torch
    from functools import partial
    from unittest.mock import patch

    with patch.object(torch, "load",
                      partial(torch.load, map_location="cpu")):
        return loader()
