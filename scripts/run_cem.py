import argparse
import json
from dataclasses import asdict
from pathlib import Path

import stable_worldmodel as swm

from cjepa_ac.data.pusht import prepare_evaluation
from cjepa_ac.envs.pusht import PushTConfig, make_world
from cjepa_ac.models.world_model import load_world_model, resolve_device
from cjepa_ac.planning.cem import CEMConfig
from cjepa_ac.evaluation.pusht import evaluate


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--mode",
        choices=["quick", "smoke", "full"],
        default="quick",
    )
    parser.add_argument(
        "--trust-checkpoint",
        action="store_true",
    )

    args = parser.parse_args()
    device = resolve_device(args.device)

    settings = {
        "quick": (1, 1, 25, 8, 1, 4),
        "smoke": (4, 4, 50, 150, 15, 30),
        "full": (50, 4, 50, 300, 30, 30),
    }

    episodes_n, envs_n, budget, samples, iterations, topk = \
        settings[args.mode]

    config = CEMConfig(
        seed=args.seed,
        num_samples=samples,
        iterations=iterations,
        topk=topk,
    )

    dataset, process, transform, episodes, starts = \
        prepare_evaluation(
            seed=args.seed,
            num_episodes=episodes_n,
        )

    model = load_world_model(
        cache_dir="checkpoints",
        device=device,
        trust_checkpoint=args.trust_checkpoint,
    )

    solver = swm.solver.CEMSolver(
        model=model,
        batch_size=1,
        num_samples=config.num_samples,
        var_scale=config.var_scale,
        n_steps=config.iterations,
        topk=config.topk,
        device=device,
        seed=config.seed,
    )

    policy = swm.policy.WorldModelPolicy(
        solver=solver,
        config=swm.PlanConfig(
            horizon=config.horizon,
            receding_horizon=config.receding_horizon,
            action_block=config.action_block,
        ),
        process=process,
        transform=transform,
    )

    world = make_world(
        PushTConfig(
            num_envs=envs_n,
            eval_budget=budget,
        )
    )

    try:
        results = evaluate(
            world, policy, dataset,
            episodes, starts,
            device=device,
            budget=budget,
        )
    finally:
        if hasattr(world, "close"):
            world.close()

    results["metadata"] = {
        "method": "cem",
        "mode": args.mode,
        "seed": args.seed,
        "device": str(device),
        "num_envs": envs_n,
        "cem_config": asdict(config),
        "available_videos": len(list(
            Path("checkpoints/pusht_expert_train/videos")
            .glob("*_pixels.mp4")
        )),
    }

    output = Path(
        f"results/cem_{args.mode}_seed{args.seed}.json"
    )

    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(results, indent=2))

    print("\n=== RESULTS ===")
    print("Success rate:", results["success_rate"])
    print("Final coverage:", results["coverage_pct"]["final_mean"])
    print("Latency:", results["inference_time_ms"]["per_env_step_ms"])
    print("Saved to:", output)


if __name__ == "__main__":
    main()
