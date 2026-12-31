"""Run the complete independent Uniform Actor-Critic experiment."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "checkpoints"

DRIVE_URL = (
    "https://drive.google.com/drive/folders/"
    "19ST8nfhZ4rMxrTfh2kgBErCcS5Kk1o-D"
)

entries = None


def log(message):
    print(f"\n[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def run(*args):
    subprocess.run(
        list(map(str, args)),
        check=True,
        cwd=ROOT,
    )


def download_original(split, filename):

    global entries

    import gdown

    target = CACHE / split / filename

    if target.exists() and target.stat().st_size > 0:
        return

    if entries is None:

        log("Reading official Google Drive index")

        entries = gdown.download_folder(
            url=DRIVE_URL,
            skip_download=True,
            quiet=True,
        )

        if not entries:
            raise RuntimeError("Cannot access official dataset index")

    wanted = f"{split}/{filename}"

    for item in entries:

        location = (
            str(getattr(item, "path", ""))
            + " "
            + str(getattr(item, "local_path", ""))
        )

        if wanted in location:

            target.parent.mkdir(parents=True, exist_ok=True)

            log(f"Downloading {wanted}")

            temporary = target.with_suffix(target.suffix + ".part")

            result = gdown.download(
                id=item.id,
                output=str(temporary),
                quiet=False,
            )

            if result is None:
                raise RuntimeError(f"Failed to download {wanted}")

            temporary.replace(target)
            return

    raise FileNotFoundError(wanted)



def download_lance():

    from huggingface_hub import snapshot_download

    target = CACHE / "pusht_full_data"

    log("Preparing complete Push-T Lance dataset")

    snapshot_download(
        repo_id="galilai-group/lewm-pusht",
        repo_type="dataset",
        local_dir=str(target),
        allow_patterns=["pusht_expert_train.lance/*"],
        max_workers=4,
    )

    return target / "pusht_expert_train.lance"


def recover_eval_videos(missing, lance_path):

    import io
    from PIL import Image
    from torchcodec.decoders import VideoDecoder

    from stage_uniform_slots import read_split
    from cjepa_ac.data.lance_pixels import LancePixels

    root = CACHE / "pusht_expert_train"

    log("Verifying original trajectories against Lance dataset")

    split = read_split(root, require_videos=False)

    frames = LancePixels(lance_path, split)

    videos = root / "videos"
    videos.mkdir(parents=True, exist_ok=True)

    report = CACHE / "uniform_eval_sources.json"

    converted = set()

    if report.exists():
        converted.update(
            json.loads(report.read_text())["converted_episodes"]
        )

    for episode in missing:

        log(f"Recovering evaluation video: episode {episode}")

        rows = frames.mapping[frames.groups[episode]]

        pixels = frames.dataset.take(
            rows.tolist(),
            columns=["pixels"],
        )["pixels"].to_pylist()

        images = []

        for value in pixels:

            if isinstance(value, dict):
                value = value["bytes"]

            image = Image.open(io.BytesIO(value)).convert("RGB")

            images.append(np.asarray(image, dtype=np.uint8))

        array = np.stack(images)

        height, width = array.shape[1:3]

        target = videos / f"{episode}_pixels.mp4"
        temporary = videos / f"{episode}_pixels.tmp.mp4"

        subprocess.run(
            [
                "ffmpeg", "-y",
                "-loglevel", "error",
                "-f", "rawvideo",
                "-pixel_format", "rgb24",
                "-video_size", f"{width}x{height}",
                "-framerate", "10",
                "-i", "pipe:0",
                "-c:v", "libx264rgb",
                "-crf", "0",
                "-preset", "fast",
                str(temporary),
            ],
            input=array.tobytes(),
            check=True,
        )

        decoder = VideoDecoder(str(temporary), device="cpu")

        if len(decoder) != len(rows):
            raise RuntimeError(f"Incorrect frame count: {episode}")

        del decoder

        temporary.replace(target)

        converted.add(episode)

        report.write_text(json.dumps({
            "source": "galilai-group/lewm-pusht",
            "converted_episodes": sorted(converted),
        }, indent=2))

        log(f"[OK] Episode {episode}: {len(rows)} frames recovered")


def prepare_data():

    import datasets

    for split in ("pusht_expert_train", "pusht_expert_val"):

        root = CACHE / split

        for filename in ("state.json", "dataset_info.json"):
            download_original(split, filename)

        state = json.loads((root / "state.json").read_text())

        for entry in state["_data_files"]:
            download_original(split, entry["filename"])

    train = datasets.load_from_disk(
        str(CACHE / "pusht_expert_train")
    )

    val = datasets.load_from_disk(
        str(CACHE / "pusht_expert_val")
    )

    train_ids = sorted(set(train["episode_idx"]))
    val_ids = sorted(set(val["episode_idx"]))

    assert len(train_ids) == 18685
    assert len(val_ids) == 21

    log(f"Training episodes: {len(train_ids)}")
    log(f"Validation episodes: {len(val_ids)}")


    missing_eval = []

    for episode in range(49):

        try:

            download_original(
                "pusht_expert_train",
                f"videos/{episode}_pixels.mp4",
            )

        except (FileNotFoundError, RuntimeError) as error:

            log(f"Original video unavailable: {episode}: {error}")
            missing_eval.append(episode)

    for episode in val_ids:

        download_original(
            "pusht_expert_val",
            f"videos/{episode}_pixels.mp4",
        )

    lance_path = None

    if missing_eval:

        log(f"Missing evaluation videos: {len(missing_eval)}")

        lance_path = download_lance()

        recover_eval_videos(missing_eval, lance_path)

    videos = CACHE / "pusht_expert_train" / "videos"

    complete = all(
        (videos / f"{ep}_pixels.mp4").is_file()
        and (videos / f"{ep}_pixels.mp4").stat().st_size > 0
        for ep in train_ids
    )

    if complete and not (
        CACHE / "uniform_eval_sources.json"
    ).exists():

        log("Using complete original MP4 dataset")
        return []

    if lance_path is None:
        lance_path = download_lance()

    return ["--lance-dir", lance_path]



def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seeds", nargs="+", type=int,
        default=[0, 1, 2, 3, 4],
    )

    parser.add_argument("--device", default="auto")

    args = parser.parse_args()

    os.chdir(ROOT)

    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ["SDL_VIDEODRIVER"] = "dummy"

    started = time.time()

    cfg = json.loads(
        Path("configs/uniform_full.json").read_text()
    )

    assert cfg["total_steps"] == 100000
    assert cfg["batch_size"] == 256
    assert cfg["final_eval_episodes"] == 50

    log("[1/4] FULL UNIFORM CONFIGURATION")
    print(json.dumps(cfg, indent=2), flush=True)

    log("[2/4] PREPARING WORLD MODEL AND DATASET")

    checkpoint = CACHE / "pusht_videosaur_1_epoch_30_object.ckpt"

    if not checkpoint.exists():
        run("bash", "scripts/download_checkpoint.sh")

    data_args = prepare_data()

    slots_dir = CACHE / "uniform_staged"

    log("[3/4] EXTRACTING INDEPENDENT VIDEOSAUR SLOTS")

    run(
        sys.executable, "-u",
        "scripts/stage_uniform_slots.py",
        "--cache-dir", CACHE,
        "--output", slots_dir,
        "--device", args.device,
        "--trust-checkpoint",
        *data_args,
    )

    log("[4/4] FULL UNIFORM ACTOR-CRITIC TRAINING")

    results = []

    for seed in args.seeds:

        log(f"SEED {seed}: 100000 TRAINING UPDATES")

        run(
            sys.executable, "-u",
            "scripts/train_uniform_full.py",
            "--seed", seed,
            "--device", args.device,
            "--cache-dir", CACHE,
            "--slots-dir", slots_dir,
            "--imag-horizon", 3,
            "--trust-checkpoint",
        )

        path = ROOT / "results/uniform_full" / f"uniform_h3_s{seed}.json"

        result = json.loads(path.read_text())

        row = {
            "seed": seed,
            "success_rate": result["success_rate"],
            "coverage": result["coverage_pct"]["final_mean"],
            "latency": result["inference_time_ms"]["per_env_step_ms"],
        }

        results.append(row)

        log(f"SEED {seed} COMPLETED")
        print(json.dumps(row, indent=2), flush=True)

    summary = {}

    for metric in ("success_rate", "coverage", "latency"):

        values = [r[metric] for r in results]

        summary[metric] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1))
            if len(values) > 1 else None,
        }

    output = {
        "results": results,
        "summary": summary,
        "training_data": json.loads(
            (slots_dir / "manifest.json").read_text()
        ),
    }

    path = ROOT / "results/uniform_full/summary.json"

    path.write_text(json.dumps(output, indent=2))

    log("FULL EXPERIMENT COMPLETED")

    print(json.dumps(output, indent=2), flush=True)

    print(
        f"Total runtime: {(time.time() - started) / 3600:.2f} hours",
        flush=True,
    )


if __name__ == "__main__":
    main()
