import argparse
import json
import random
import time
from pathlib import Path

import datasets
import numpy as np
import torch

from cjepa_ac.actor_critic.full import FullAgent
from cjepa_ac.actor_critic.policy import UniformPolicy
from cjepa_ac.actor_critic.replay import Replay

from cjepa_ac.actor_critic.uniform import (
    imagine,
    observation,
    uniform_reward,
)

from cjepa_ac.data.pusht import prepare_evaluation
from cjepa_ac.envs.pusht import PushTConfig, make_world
from cjepa_ac.evaluation.pusht import evaluate

from cjepa_ac.models.world_model import (
    load_world_model,
    resolve_device,
)


def load_replay(root, split):

    part = root / split

    arrays = [
        np.load(
            part / f"{name}.npy",
            allow_pickle=False,
        )
        for name in (
            "slots",
            "actions",
            "proprios",
            "ep_starts",
            "ep_lengths",
        )
    ]

    stats = json.loads(
        (root / "norm_stats.json").read_text()
    )

    return Replay(*arrays, stats=stats)


def paired_candidates(cache, seed, count, offset):

    root = cache / "pusht_expert_train"

    raw = datasets.load_from_disk(str(root))

    raw = raw.select_columns([
        "episode_idx", "step_idx",
    ]).with_format("numpy")

    ep = np.asarray(raw["episode_idx"][:])
    t = np.asarray(raw["step_idx"][:])

    # Same evaluation pool used in the reference benchmark.
    # Episode/start pairs are sampled independently.

    pool = np.arange(49)

    for episode in pool:

        video = root / "videos" / f"{episode}_pixels.mp4"

        if not video.is_file():
            raise FileNotFoundError(video)

    valid = np.zeros(len(ep), dtype=bool)

    for episode in pool:

        mask = ep == episode

        if not mask.any():
            raise ValueError(
                f"Evaluation episode missing: {episode}"
            )

        last = t[mask].max()

        valid |= mask & (t <= last - offset)

    rows = np.flatnonzero(valid)

    if len(rows) - 1 < count:
        raise ValueError("Insufficient evaluation data")

    rng = np.random.default_rng(seed)

    selected = rows[
        rng.choice(
            len(rows) - 1,
            size=count,
            replace=False,
        )
    ]

    return ep[selected], t[selected]


def atomic_save(payload, path):

    tmp = path.with_suffix(".tmp")

    torch.save(payload, tmp)

    tmp.replace(path)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--device", default="auto")

    parser.add_argument(
        "--cache-dir",
        default="checkpoints",
    )

    parser.add_argument(
        "--slots-dir",
        default="checkpoints/uniform_staged",
    )

    parser.add_argument(
        "--imag-horizon",
        type=int,
        choices=[0, 3],
        default=3,
    )

    parser.add_argument(
        "--trust-checkpoint",
        action="store_true",
    )

    args = parser.parse_args()

    cfg = json.loads(
        Path("configs/uniform_full.json").read_text()
    )

    cfg["imag_horizon"] = args.imag_horizon

    device = torch.device(
        resolve_device(args.device)
    )

    cache = Path(args.cache_dir)
    slots_dir = Path(args.slots_dir)

    if not (slots_dir / "manifest.json").exists():
        raise FileNotFoundError(
            "Run stage_uniform_slots.py first"
        )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    rng = np.random.default_rng(args.seed)

    name = f"uniform_h{args.imag_horizon}_s{args.seed}"

    out = Path("results/uniform_full")
    out.mkdir(parents=True, exist_ok=True)

    ckpt = cache / "uniform_full" / name
    ckpt.mkdir(parents=True, exist_ok=True)

    latest = ckpt / "latest.pt"
    best = ckpt / "best.pt"

    print(f"[MODEL] Loading C-JEPA on {device}")

    model = load_world_model(
        cache_dir=str(cache),
        device=device,
        trust_checkpoint=args.trust_checkpoint,
    )

    model.eval().requires_grad_(False)

    print("[DATA] Loading offline train and validation buffers")

    train = load_replay(slots_dir, "train")
    val = load_replay(slots_dir, "val")

    print(
        f"[DATA] Train: {len(train.lengths)} episodes, "
        f"{len(train.valid)} transitions",
        flush=True,
    )

    print(
        f"[DATA] Validation: {len(val.lengths)} episodes, "
        f"{len(val.valid)} transitions",
        flush=True,
    )

    # Reproduce the replay warm-up benchmark.
    for _ in range(10):
        train.sample(
            cfg["batch_size"], rng, device
        )

    agent = FullAgent(device, cfg)

    fixed_val = val.sample(
        min(256, len(val.valid)),
        np.random.default_rng(args.seed + 9999),
        device,
    )

    fixed_rewards = uniform_reward(
        fixed_val["z_next"],
        fixed_val["z_goal"],
        fixed_val["z_t"],
    )

    dataset, _, transform, _, _ = prepare_evaluation(
        cache_dir=str(cache),
        seed=args.seed,
        num_episodes=1,
    )

    eps, starts = paired_candidates(
        cache,
        args.seed,
        cfg["final_eval_episodes"],
        cfg["goal_offset"],
    )

    paired_path = out / f"paired_s{args.seed}.json"

    paired_path.write_text(json.dumps({
        "episodes_idx": eps.tolist(),
        "start_steps": starts.tolist(),
        "goal_offset_steps": cfg["goal_offset"],
        "eval_budget": cfg["eval_budget"],
    }, indent=2))

    print(f"[DATA] Paired evaluation: {paired_path}")

    step0 = 0
    best_score = None
    history = []

    if latest.exists():

        report = torch.load(
            latest,
            map_location="cpu",
            weights_only=True,
        )

        if report["config"] != cfg:
            raise RuntimeError(
                "Checkpoint configuration differs"
            )

        agent.load_state_dict(report["agent"])

        step0 = report["step"]

        best_score = report["best_score"]
        history = report["history"]

        rng.bit_generator.state = report["numpy_rng"]

        random.setstate(report["python_rng"])

        torch.set_rng_state(report["torch_rng"])

        if device.type == "cuda":
            torch.cuda.set_rng_state(
                report["cuda_rng"], device=device
            )

        print(f"[RESUME] Restored step {step0}")

    def checkpoint(step):

        result = {
            "step": step,
            "config": cfg,
            "agent": agent.state_dict(),
            "norm_stats": train.stats,
            "best_score": best_score,
            "history": history,
            "numpy_rng": rng.bit_generator.state,
            "python_rng": random.getstate(),
            "torch_rng": torch.get_rng_state(),
        }

        if device.type == "cuda":
            result["cuda_rng"] = (
                torch.cuda.get_rng_state(device)
            )

        return result

    def closed_loop(count):

        policy = UniformPolicy(
            model,
            agent.actor,
            train.stats,
            transform["pixels"],
            device,
        )

        world = make_world(
            PushTConfig(
                num_envs=cfg["num_envs"],
                eval_budget=cfg["eval_budget"],
            )
        )

        try:

            return evaluate(
                world,
                policy,
                dataset,
                eps[:count],
                starts[:count],
                device=device,
                budget=cfg["eval_budget"],
            )

        finally:

            if hasattr(world, "close"):
                world.close()

            agent.actor.train()

    @torch.no_grad()
    def validation():

        a = agent.actor(
            *observation(fixed_val)
        )

        mask = (
            fixed_val["goal_offset"] > 0
        ).float()

        mse = (
            (
                a - fixed_val["a_t"]
            ).square().mean(-1) * mask
        ).sum() / mask.sum().clamp_min(1)

        td_loss = agent.critic_loss(
            fixed_val,
            fixed_rewards,
        )

        return {
            "val_action_mse": float(mse),
            "val_td_loss": float(td_loss),
        }

    start_time = time.perf_counter()

    records = []

    print(
        f"[TRAIN] {name}: "
        f"{cfg['total_steps']} updates",
        flush=True,
    )

    for step in range(
        step0 + 1,
        cfg["total_steps"] + 1,
    ):

        agent.actor.train()
        agent.critic.train()

        batch = train.sample(
            cfg["batch_size"],
            rng,
            device,
        )

        imagined = None

        if (
            args.imag_horizon
            and step >= cfg["imag_warmup"]
            and step % cfg["imag_every"] == 0
        ):

            imagined = imagine(
                model,
                agent.actor,
                batch,
                horizon=args.imag_horizon,
                max_batch=cfg["imag_batch_size"],
            )

        metrics = agent.update(
            batch,
            imagined,
            step,
        )

        records.append(metrics)

        if step % cfg["log_every"] == 0:

            keys = sorted({
                k for item in records
                for k in item
            })

            log = {
                k: float(np.mean([
                    item[k]
                    for item in records
                    if k in item
                ]))
                for k in keys
            }

            log["step"] = step

            log["elapsed_seconds"] = (
                time.perf_counter() - start_time
            )

            records.clear()

            if step % cfg["val_every"] == 0:
                log.update(validation())

            if step % cfg["eval_every"] == 0:

                print(
                    f"[EVAL] Evaluating checkpoint {step}",
                    flush=True,
                )

                result = closed_loop(
                    cfg["periodic_eval_episodes"]
                )

                sr = float(result["success_rate"])

                coverage = float(
                    result["coverage_pct"]["final_mean"]
                )

                score = (
                    sr,
                    coverage,
                    -log["val_action_mse"],
                )

                log.update({
                    "eval_success_rate": sr,
                    "eval_coverage": coverage,
                })

                if best_score is None or (
                    tuple(score) > tuple(best_score)
                ):

                    best_score = list(score)

                    atomic_save(
                        checkpoint(step),
                        best,
                    )

                    print(
                        f"[BEST] Step {step}: "
                        f"success={sr:.2f}%, "
                        f"coverage={coverage:.2f}%",
                        flush=True,
                    )

            history.append(log)

            print(
                json.dumps(log),
                flush=True,
            )

        if step % cfg["save_every"] == 0:

            atomic_save(
                checkpoint(step),
                latest,
            )

            (out / f"{name}_history.json").write_text(
                json.dumps(history, indent=2)
            )

            print(
                f"[CHECKPOINT] Saved step {step}",
                flush=True,
            )

    if not best.exists():
        raise RuntimeError(
            "No best checkpoint was selected"
        )

    print("[FINAL] Loading best checkpoint")

    selected = torch.load(
        best,
        map_location="cpu",
        weights_only=True,
    )

    agent.load_state_dict(selected["agent"])

    result = closed_loop(
        cfg["final_eval_episodes"]
    )

    result["metadata"] = {
        "method": "uniform_actor_critic",
        "seed": args.seed,
        "imagination_horizon": args.imag_horizon,
        "training_updates": cfg["total_steps"],
        "best_step": selected["step"],
        "config": cfg,
        "training_slots": "independently extracted",
    }

    path = out / f"{name}.json"

    path.write_text(
        json.dumps(result, indent=2)
    )

    print(f"[OK] Saved final results: {path}")

    print(json.dumps({
        "success_rate": result["success_rate"],
        "coverage_pct": result["coverage_pct"],
        "inference_time_ms": result["inference_time_ms"],
    }, indent=2))


if __name__ == "__main__":
    main()
