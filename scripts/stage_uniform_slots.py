import argparse
import hashlib
import json
from pathlib import Path

import datasets
import numpy as np
import torch

from torchvision.transforms import v2

from cjepa_ac.actor_critic.replay import encode_video
from cjepa_ac.models.world_model import (
    load_world_model,
    resolve_device,
)


def read_split(root, require_videos=True):

    if not (root / "state.json").exists():
        raise FileNotFoundError(
            f"Missing official dataset: {root}"
        )

    raw = datasets.load_from_disk(str(root))

    raw = raw.select_columns([
        "episode_idx",
        "step_idx",
        "action",
        "proprio",
    ]).with_format("numpy")

    episodes = np.asarray(raw["episode_idx"][:])
    steps = np.asarray(raw["step_idx"][:])

    actions = np.asarray(
        raw["action"][:], dtype=np.float32
    )

    proprio = np.asarray(
        raw["proprio"][:], dtype=np.float32
    )

    ids = np.unique(episodes)

    order = np.lexsort((steps, episodes))

    sorted_eps = episodes[order]

    boundaries = np.r_[
        0,
        np.flatnonzero(
            sorted_eps[1:] != sorted_eps[:-1]
        ) + 1,
        len(order),
    ]

    groups = {
        int(e): order[
            boundaries[i]:boundaries[i + 1]
        ]
        for i, e in enumerate(ids)
    }

    missing = [
        e for e in groups
        if not (
            root / "videos" / f"{e}_pixels.mp4"
        ).is_file()
        or (
            root / "videos" / f"{e}_pixels.mp4"
        ).stat().st_size == 0
    ]

    print(
        f"[DATA] {root.name}: "
        f"{len(ids)} episodes, "
        f"{len(raw)} frames, "
        f"{len(missing)} missing videos",
        flush=True,
    )

    if missing and require_videos:
        raise RuntimeError(
            f"Incomplete official dataset. "
            f"Missing {len(missing)} videos. "
            f"First IDs: {missing[:20]}"
        )

    return raw, groups, steps, actions, proprio


class RunningStats:

    def __init__(self, dimensions):
        self.sum = np.zeros(dimensions, dtype=np.float64)
        self.square = np.zeros(dimensions, dtype=np.float64)
        self.count = np.zeros(dimensions, dtype=np.int64)

    def update(self, x):

        finite = np.isfinite(x)

        clean = np.where(
            finite, x, 0
        ).astype(np.float64)

        self.sum += clean.sum(axis=0)
        self.square += (clean ** 2).sum(axis=0)
        self.count += finite.sum(axis=0)

    def result(self):

        count = np.maximum(self.count, 1)

        mean = self.sum / count

        variance = (
            self.square / count - mean ** 2
        )

        std = np.sqrt(
            np.maximum(variance, 1e-12)
        )

        return mean.tolist(), std.tolist()


def stage_split(
    model,
    transform,
    device,
    source,
    output,
    split_data,
    cache_dir,
    encoder=encode_video,
):

    raw, groups, steps, actions, proprio = split_data

    output.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    lengths = []
    ids = []

    for index, (episode, rows) in enumerate(
        groups.items(), start=1
    ):

        if not np.array_equal(
            steps[rows], np.arange(len(rows))
        ):
            raise ValueError(
                f"Incorrect frame ordering: {episode}"
            )

        path = cache_dir / f"{episode}.npy"

        if not path.exists():

            slots = encoder(
                model=model,
                path=(
                    source / "videos"
                    / f"{episode}_pixels.mp4"
                ),
                transform=transform,
                device=device,
                frames_count=len(rows),
                chunk_size=8,
            )

            if slots.ndim != 3:
                raise ValueError(
                    f"Invalid slot shape: {slots.shape}"
                )

            if slots.shape[1:] != (4, 128):
                raise ValueError(
                    f"Expected four 128-D slots: {slots.shape}"
                )

            if not np.isfinite(slots).all():
                raise FloatingPointError(
                    f"Invalid slots in episode {episode}"
                )

            tmp = path.with_suffix(".tmp.npy")

            np.save(
                tmp,
                slots.astype(np.float32),
                allow_pickle=False,
            )

            tmp.replace(path)

        slots = np.load(
            path,
            mmap_mode="r",
            allow_pickle=False,
        )

        n = min(len(slots), len(rows))

        if n == 0:
            raise ValueError(f"Empty episode {episode}")

        lengths.append(n)
        ids.append(episode)

        if (
            index == 1
            or index % 20 == 0
            or index == len(groups)
        ):
            print(
                f"[SLOTS] {source.name}: "
                f"{index}/{len(groups)}",
                flush=True,
            )

    lengths = np.asarray(lengths, dtype=np.int64)

    starts = np.r_[
        0, np.cumsum(lengths)[:-1]
    ]

    total = int(lengths.sum())

    print(
        f"[PACK] Writing {total} frames",
        flush=True,
    )

    z = np.lib.format.open_memmap(
        output / "slots.npy",
        mode="w+",
        dtype=np.float32,
        shape=(total, 4, 128),
    )

    a = np.lib.format.open_memmap(
        output / "actions.npy",
        mode="w+",
        dtype=np.float32,
        shape=(total, actions.shape[-1]),
    )

    p = np.lib.format.open_memmap(
        output / "proprios.npy",
        mode="w+",
        dtype=np.float32,
        shape=(total, proprio.shape[-1]),
    )

    action_stats = RunningStats(actions.shape[-1])

    proprio_stats = RunningStats(proprio.shape[-1])

    for episode, start, n in zip(
        ids, starts, lengths
    ):

        rows = groups[episode][:n]

        slots = np.load(
            cache_dir / f"{episode}.npy",
            mmap_mode="r",
            allow_pickle=False,
        )

        raw_a = actions[rows]
        raw_p = proprio[rows]

        action_stats.update(raw_a)
        proprio_stats.update(raw_p)

        z[start:start + n] = slots[:n]

        a[start:start + n] = np.nan_to_num(
            raw_a, nan=0.0, posinf=0.0, neginf=0.0
        )

        p[start:start + n] = np.nan_to_num(
            raw_p, nan=0.0, posinf=0.0, neginf=0.0
        )

    z.flush()
    a.flush()
    p.flush()

    np.save(output / "ep_starts.npy", starts)
    np.save(output / "ep_lengths.npy", lengths)
    np.save(output / "ep_ids.npy", np.asarray(ids))

    am, ast = action_stats.result()
    pm, pst = proprio_stats.result()

    print(
        f"[OK] {source.name}: "
        f"{len(ids)} episodes, {total} frames",
        flush=True,
    )

    return {
        "action_mean": am,
        "action_std": ast,
        "proprio_mean": pm,
        "proprio_std": pst,
    }, {
        "episodes": len(ids),
        "frames": total,
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--cache-dir",
        default="checkpoints",
    )

    parser.add_argument(
        "--output",
        default="checkpoints/uniform_staged",
    )

    parser.add_argument(
        "--device",
        default="auto",
    )

    parser.add_argument(
        "--trust-checkpoint",
        action="store_true",
    )

    parser.add_argument("--lance-dir", type=Path)
    args = parser.parse_args()

    root = Path(args.cache_dir)
    output = Path(args.output)

    output.mkdir(parents=True, exist_ok=True)

    train_root = root / "pusht_expert_train"
    val_root = root / "pusht_expert_val"

    print("[1/4] Checking complete official datasets")

    train = read_split(
        train_root, require_videos=args.lance_dir is None
    )
    val = read_split(val_root)

    if len(train[1]) != 18685 or len(val[1]) != 21:
        raise RuntimeError(
            "Dataset appears to be a reduced subset. "
            "Full experiment requires complete train/val data."
        )

    checkpoint = root / (
        "pusht_videosaur_1_epoch_30_object.ckpt"
    )

    training_pixels = "original MP4" if args.lance_dir is None else "galilai-group/lewm-pusht Lance"

    signature_data = {
        "training_pixels": training_pixels,
        "checkpoint_size": checkpoint.stat().st_size,
        "checkpoint_mtime": checkpoint.stat().st_mtime_ns,
        "train_fingerprint": train[0]._fingerprint,
        "val_fingerprint": val[0]._fingerprint,
        "resolution": 196,
        "chunk_size": 8,
        "seed": 0,
    }

    signature = hashlib.sha256(
        json.dumps(
            signature_data, sort_keys=True
        ).encode()
    ).hexdigest()[:16]

    manifest = output / "manifest.json"

    required = [
        output / split / f"{name}.npy"
        for split in ("train", "val")
        for name in (
            "slots",
            "actions",
            "proprios",
            "ep_starts",
            "ep_lengths",
            "ep_ids",
        )
    ]

    if manifest.exists():

        previous = json.loads(manifest.read_text())

        if (
            previous.get("signature") == signature
            and all(p.exists() for p in required)
            and (output / "norm_stats.json").exists()
        ):
            print("[OK] Reusing independently extracted slots")
            return

    device = torch.device(
        resolve_device(args.device)
    )

    torch.manual_seed(0)

    if device.type == "cuda":
        torch.cuda.manual_seed_all(0)

    print(f"[2/4] Loading original C-JEPA on {device}")

    model = load_world_model(
        cache_dir=str(root),
        device=device,
        trust_checkpoint=args.trust_checkpoint,
    )

    model.eval().requires_grad_(False)

    transform = v2.Compose([
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Resize((196, 196)),
        v2.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    train_encoder = encode_video

    if args.lance_dir is not None:
        from cjepa_ac.data.lance_pixels import LancePixels
        train_encoder = LancePixels(args.lance_dir, train)

    print("[3/4] Extracting training slots")

    stats, train_meta = stage_split(
        model,
        transform,
        device,
        train_root,
        output / "train",
        train,
        output / "encoded" / signature / "train",
        encoder=train_encoder,
    )

    print("[4/4] Extracting validation slots")

    _, val_meta = stage_split(
        model,
        transform,
        device,
        val_root,
        output / "val",
        val,
        output / "encoded" / signature / "val",
    )

    (output / "norm_stats.json").write_text(
        json.dumps(stats, indent=2)
    )

    manifest.write_text(json.dumps({
        "signature": signature,
        "source": "official Push-T",
        "slots": "independently extracted",
        "training_pixels": training_pixels,
        "train": train_meta,
        "val": val_meta,
    }, indent=2))

    print("[OK] Full latent dataset ready")


if __name__ == "__main__":
    main()
