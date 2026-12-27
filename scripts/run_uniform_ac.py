import argparse
import json
from pathlib import Path

import datasets
import numpy as np
import torch

from cjepa_ac.actor_critic.policy import UniformPolicy
from cjepa_ac.actor_critic.replay import Replay, stage_quick
from cjepa_ac.actor_critic.uniform import TD3BC, imagine

from cjepa_ac.data.pusht import prepare_evaluation
from cjepa_ac.envs.pusht import PushTConfig, make_world
from cjepa_ac.evaluation.pusht import evaluate

from cjepa_ac.models.world_model import (
    load_world_model,
    resolve_device,
)


def main():

    parser = argparse.ArgumentParser(
        description="Uniform latent Actor-Critic"
    )

    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument(
        "--mode",
        choices=["quick", "staged"],
        default="quick",
    )

    parser.add_argument("--steps", type=int)

    parser.add_argument(
        "--imag-horizon",
        type=int,
        choices=[0, 3],
        default=3,
    )

    parser.add_argument("--slots-dir", type=Path)
    parser.add_argument("--paired-eval", type=Path)

    parser.add_argument(
        "--trust-checkpoint",
        action="store_true",
    )

    args = parser.parse_args()

    device = torch.device(
        resolve_device(args.device)
    )

    torch.manual_seed(args.seed)

    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    rng = np.random.default_rng(args.seed)

    quick = args.mode == "quick"

    total = (
        args.steps
        if args.steps is not None
        else (100 if quick else 100000)
    )

    if total < 2:
        raise ValueError("At least two updates required")

    batch_size, warmup = (
        (32, 10) if quick else (256, 10000)
    )

    root = Path("checkpoints/pusht_expert_train")

    print("[DATA] Loading Push-T", flush=True)

    raw = datasets.load_from_disk(
        str(root)
    ).with_format("numpy")

    ep = np.asarray(raw["episode_idx"][:])
    t = np.asarray(raw["step_idx"][:])

    available = sorted(
        int(p.name.split("_")[0])
        for p in (root / "videos").glob("*_pixels.mp4")
        if p.stat().st_size > 0
    )

    lengths = {
        int(e): int(t[ep == e].max()) + 1
        for e in available
        if np.any(ep == e)
    }

    valid = [
        e for e in available
        if lengths.get(e, 0) > 25
    ]

    if len(valid) < 2:
        raise ValueError("Need at least two valid episodes")

    dataset, _, transform, eval_eps, eval_starts = (
        prepare_evaluation(
            seed=args.seed,
            num_episodes=1 if quick else 50,
        )
    )

    pairs = None

    if args.paired_eval:

        pairs = json.loads(
            args.paired_eval.read_text()
        )

        eval_eps = np.asarray(pairs["episodes_idx"])
        eval_starts = np.asarray(pairs["start_steps"])

        if (
            len(eval_eps) != len(eval_starts)
            or not len(eval_eps)
            or not all(
                int(e) in valid
                and 0 <= int(s)
                and int(s) + 25 < lengths[int(e)]
                for e, s in zip(eval_eps, eval_starts)
            )
        ):
            raise ValueError(
                "Paired evaluation references unavailable data"
            )

        if pairs["goal_offset_steps"] != 25:
            raise ValueError("Expected goal offset 25")

    elif quick:

        holdout = valid[-max(1, len(valid) // 4):]

        eval_eps = np.array([
            holdout[args.seed % len(holdout)]
        ])

        eval_starts = np.array([0])

    print(
        f"[MODEL] Loading frozen C-JEPA on {device}",
        flush=True,
    )

    model = load_world_model(
        cache_dir="checkpoints",
        device=device,
        trust_checkpoint=args.trust_checkpoint,
    )

    model.eval()
    model.requires_grad_(False)

    if quick:

        train_ids = [
            e
            for e in valid[:-max(1, len(valid) // 4)]
            if e not in set(eval_eps.tolist())
        ][:8]

        if not train_ids:
            raise ValueError("No independent training videos")

        replay = stage_quick(
            model,
            raw,
            transform["pixels"],
            device,
            train_ids,
            root,
        )

        print(
            f"[DATA] Training episodes: {train_ids}",
            flush=True,
        )

        print(
            f"[DATA] Evaluation episodes: {eval_eps.tolist()}",
            flush=True,
        )

    else:

        if args.slots_dir is None:
            raise ValueError(
                "Staged mode requires --slots-dir"
            )

        replay = Replay.from_staged(args.slots_dir)

        train_ids = None

    dimensions = (
        replay.slots.shape[-1],
        replay.proprio.shape[-1],
        5 * replay.actions.shape[-1],
    )

    agent = TD3BC(dimensions, device, total)

    history = []

    save_dir = Path("checkpoints/uniform_ac")
    save_dir.mkdir(parents=True, exist_ok=True)

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    stem = (
        f"uniform_{args.mode}"
        f"_h{args.imag_horizon}"
        f"_s{args.seed}"
    )

    print(
        f"[TRAIN] Updates: {total}",
        flush=True,
    )

    print(
        f"[TRAIN] Imagination horizon: {args.imag_horizon}",
        flush=True,
    )

    for step in range(1, total + 1):

        batch = replay.sample(
            batch_size, rng, device
        )

        imagined = None

        if (
            args.imag_horizon
            and step >= warmup
            and step % 2 == 0
        ):
            imagined = imagine(
                model,
                agent.actor,
                batch,
                args.imag_horizon,
            )

        metrics = agent.update(
            batch, imagined, step
        )

        if (
            step == 1
            or step % max(1, total // 20) == 0
            or step == total
        ):

            record = dict(step=step, **metrics)

            history.append(record)

            print(record, flush=True)

        if step % 10000 == 0 or step == total:

            tmp = save_dir / f"{stem}.tmp"

            torch.save({
                "actor": agent.actor.state_dict(),
                "critic": agent.critic.state_dict(),
                "dimensions": dimensions,
                "norm_stats": replay.stats,
                "step": step,
                "reward": "uniform_dist",
                "imagination_horizon": args.imag_horizon,
                "actor_optimizer": agent.actor_opt.state_dict(),
                "critic_optimizer": agent.critic_opt.state_dict(),
            }, tmp)

            tmp.replace(save_dir / f"{stem}.pt")

    (results_dir / f"{stem}_training.json").write_text(
        json.dumps(history, indent=2)
    )

    print("[OK] Training completed", flush=True)

    print("[EVAL] Starting Push-T evaluation", flush=True)

    policy = UniformPolicy(
        model,
        agent.actor,
        replay.stats,
        transform["pixels"],
        device,
    )

    budget = (
        int(pairs["eval_budget"])
        if pairs is not None
        else 50
    )

    world = make_world(
        PushTConfig(
            num_envs=1 if quick else 4,
            eval_budget=budget,
        )
    )

    try:

        result = evaluate(
            world,
            policy,
            dataset,
            eval_eps,
            eval_starts,
            device=device,
            budget=budget,
        )

    finally:

        if hasattr(world, "close"):
            world.close()

    result["metadata"] = {
        "method": "actor_critic",
        "reward": "uniform_dist",
        "imagination_horizon": args.imag_horizon,
        "seed": args.seed,
        "device": str(device),
        "mode": args.mode,
        "training_updates": total,
        "train_episode_ids": train_ids,
        "paired_eval": (
            str(args.paired_eval)
            if args.paired_eval
            else None
        ),
    }

    path = results_dir / f"{stem}.json"

    path.write_text(
        json.dumps(result, indent=2)
    )

    print(f"[OK] Results saved: {path}", flush=True)

    print(json.dumps({
        k: result[k]
        for k in (
            "success_rate",
            "coverage_pct",
            "inference_time_ms",
        )
    }, indent=2))


if __name__ == "__main__":
    main()
