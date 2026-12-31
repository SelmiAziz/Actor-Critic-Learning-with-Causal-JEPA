"""Read full Push-T training pixels from the Lance distribution."""

import io

import numpy as np
import torch
from PIL import Image


class LancePixels:

    def __init__(self, path, split):

        import lance

        raw, self.groups, steps, actions, proprio = split

        episodes = np.asarray(raw["episode_idx"][:])
        order = np.lexsort((steps, episodes))

        self.dataset = lance.dataset(str(path))

        meta = self.dataset.to_table(
            columns=["episode_idx", "step_idx", "action", "proprio"]
        )

        ep = np.asarray(meta["episode_idx"].to_pylist())
        st = np.asarray(meta["step_idx"].to_pylist())

        lance_order = np.lexsort((st, ep))

        np.testing.assert_array_equal(
            episodes[order], ep[lance_order]
        )

        np.testing.assert_array_equal(
            steps[order], st[lance_order]
        )

        for name, original in (
            ("action", actions),
            ("proprio", proprio),
        ):

            converted = np.asarray(
                meta[name].to_pylist(),
                dtype=np.float32,
            )

            np.testing.assert_allclose(
                original[order],
                converted[lance_order],
                atol=1e-5,
                rtol=1e-5,
                equal_nan=True,
            )

            print(f"[OK] Verified {name} alignment", flush=True)

        self.mapping = np.empty(len(episodes), dtype=np.int64)
        self.mapping[order] = lance_order

        print(
            f"[OK] Verified all {len(self.groups)} training episodes",
            flush=True,
        )

    @torch.inference_mode()
    def __call__(
        self,
        model,
        path,
        transform,
        device,
        frames_count,
        chunk_size=8,
    ):

        episode = int(path.name.split("_")[0])

        rows = self.mapping[self.groups[episode]]

        pixels = self.dataset.take(
            rows.tolist(),
            columns=["pixels"],
        )["pixels"].to_pylist()

        previous = None
        parts = []

        for i in range(0, len(pixels), chunk_size):

            frames = []

            for value in pixels[i:i + chunk_size]:

                if isinstance(value, dict):
                    value = value["bytes"]

                image = Image.open(io.BytesIO(value)).convert("RGB")
                frames.append(transform(image))

            images = torch.stack(frames)[None].to(device)

            features = model.encoder(
                images.float()
            )["features"]

            initial = (
                model.initializer(batch_size=1)
                if previous is None
                else previous
            )

            slots = model.slot_attention(
                initial, features
            )["state"]

            previous = slots[:, -1].detach()

            parts.append(slots[0].float().cpu().numpy())

        return np.concatenate(parts)
