"""Evaluate the pretrained Causal-JEPA CEM baseline."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model-only", action="store_true")
    parser.add_argument("--trust-checkpoint", action="store_true")

    args = parser.parse_args()

    from cjepa_ac.models.world_model import (
        load_world_model,
        resolve_device,
    )
    from cjepa_ac.planning import CEMConfig, make_cem_solver

    device = resolve_device(args.device)

    print(f"Device: {device}", flush=True)

    model = load_world_model(
        device=device,
        trust_checkpoint=args.trust_checkpoint,
    )

    config = CEMConfig(seed=args.seed)

    solver = make_cem_solver(model, config, device)

    print("\n=== WORLD MODEL ===")
    print("Architecture:", type(model).__name__)
    print("Parameters:", sum(p.numel() for p in model.parameters()))
    print(
        "Trainable parameters:",
        sum(p.numel() for p in model.parameters() if p.requires_grad),
    )

    print("\n=== CEM ===")
    print("Solver:", type(solver).__name__)
    print("Configuration:", config)

    if args.model_only:
        print("\nWorld model and CEM initialized successfully.")
        return

    dataset = Path("checkpoints/pusht_expert_train")

    if not dataset.is_dir():
        raise FileNotFoundError(
            f"Missing evaluation dataset: {dataset}"
        )

    print(json.dumps(vars(config), indent=2))
    print("Dataset available. Evaluation loop is the next module.")


if __name__ == "__main__":
    main()
