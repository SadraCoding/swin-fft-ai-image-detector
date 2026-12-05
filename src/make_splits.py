"""Create reproducible train, validation, and test CSVs from ArtiFact metadata.

The default split holds four generators out for an unseen-generator test set.
Use ``--all-generators`` for a seen-generator split, or ``--full`` to use every
image in a 95/5 train/validation split.
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(os.environ.get("TRUSTCHECK_HOME", Path(__file__).resolve().parents[1])).expanduser()
DEFAULT_UNSEEN = {"glide", "latent_diffusion", "projected_gan", "star_gan"}
REAL_WEIGHTS = {
    "coco": 0.19,
    "imagenet": 0.19,
    "lsun": 0.19,
    "ffhq": 0.16,
    "celebahq": 0.09,
    "afhq": 0.07,
    "pro_gan": 0.05,
    "cycle_gan": 0.03,
    "landscape": 0.02,
    "metfaces": 0.01,
}
OUTPUT_COLUMNS = ["path", "label", "generator", "source"]


def allocate(target, weights, available):
    """Allocate an integer target proportionally, respecting per-source capacity."""
    if target < 0:
        raise ValueError("target must be non-negative")
    if any(weight < 0 for weight in weights.values()):
        raise ValueError("weights must be non-negative")

    quotas = {source: 0 for source in weights}
    capacities = {
        source: max(0, int(available.get(source, 0)))
        for source, weight in weights.items()
        if weight > 0
    }
    remaining = min(int(target), sum(capacities.values()))
    active = {source for source, capacity in capacities.items() if capacity > 0}

    while active and remaining:
        total_weight = sum(weights[source] for source in active)
        ideal = {source: remaining * weights[source] / total_weight for source in active}
        capped = [source for source in active if ideal[source] >= capacities[source] - quotas[source]]

        if capped:
            for source in capped:
                amount = capacities[source] - quotas[source]
                quotas[source] += amount
                remaining -= amount
                active.remove(source)
            continue

        # Largest-remainder rounding preserves the requested total when capacity permits.
        floors = {source: int(ideal[source]) for source in active}
        for source, amount in floors.items():
            quotas[source] += amount
        remainder = remaining - sum(floors.values())
        ranked = sorted(active, key=lambda source: (-(ideal[source] - floors[source]), source))
        for source in ranked[:remainder]:
            quotas[source] += 1
        remaining = 0

    return quotas


def split_group(group, fractions, rng):
    """Shuffle a group once and return train, validation, and seen-test portions."""
    group = group.iloc[rng.permutation(len(group))]
    n_val = int(len(group) * fractions["val"])
    n_seen = int(len(group) * fractions["test_seen"])
    return (
        group.iloc[n_val + n_seen:],
        group.iloc[:n_val],
        group.iloc[n_val:n_val + n_seen],
    )


def sample_real(pool, quotas, rng):
    """Sample real images per source without exceeding the available count."""
    samples = []
    for source, count in quotas.items():
        if count:
            samples.append(pool[pool.source == source].sample(
                count, random_state=int(rng.randint(0, 2**32 - 1))
            ))
    return samples


def build_splits(raw_dir, out_dir, all_generators=False, full=False, seed=42):
    """Build split CSV files and return them as a mapping of split name to frame."""
    raw_dir = Path(raw_dir).expanduser().resolve()
    out_dir = Path(out_dir).expanduser()
    if full:
        all_generators = True

    metadata_files = sorted(raw_dir.glob("*/metadata.csv"))
    if not metadata_files:
        raise FileNotFoundError(f"No metadata.csv files found under {raw_dir}")

    frames = []
    for metadata_path in metadata_files:
        frame = pd.read_csv(metadata_path)
        missing = {"image_path", "target"} - set(frame.columns)
        if missing:
            raise ValueError(f"{metadata_path} is missing required columns: {', '.join(sorted(missing))}")
        frame["source"] = metadata_path.parent.name
        frames.append(frame)

    df = pd.concat(frames, ignore_index=True)
    if df[["image_path", "target"]].isna().any().any():
        raise ValueError("Metadata contains an empty image_path or target value")

    df["path"] = (
        str(raw_dir) + os.sep + df["source"].astype(str) + os.sep
        + df["image_path"].astype(str)
    )
    df["label"] = (pd.to_numeric(df["target"], errors="raise") != 0).astype(int)
    df["generator"] = np.where(df.label == 1, df.source, "real")

    unseen = set() if all_generators else DEFAULT_UNSEEN
    fractions = (
        {"train": 0.95, "val": 0.05, "test_seen": 0.0}
        if full else {"train": 0.90, "val": 0.05, "test_seen": 0.05}
    )
    cap_per_generator = None if full else 16_000
    cap_per_unseen_generator = 4_000
    rng = np.random.RandomState(seed)

    mode = (
        "FULL dataset (all generators, no caps, all real)"
        if full else "ALL generators in train/val/test_seen"
        if all_generators else f"holding out {sorted(unseen)}"
    )
    print("Mode:", mode)

    split_names = ["train", "val"] if full else ["train", "val", "test_seen"]
    parts = {name: [] for name in split_names}
    fake_seen = df[(df.label == 1) & ~df.source.isin(unseen)]
    for _, group in fake_seen.groupby("generator", sort=True):
        if cap_per_generator is not None:
            group = group.sample(min(cap_per_generator, len(group)),
                                 random_state=int(rng.randint(0, 2**32 - 1)))
        for name, part in zip(split_names, split_group(group, fractions, rng)):
            parts[name].append(part)

    real = df[df.label == 0]
    available = real.groupby("source").size().to_dict()
    target_real = sum(len(part) for groups in parts.values() for part in groups)
    quotas = (
        {source: int(count) for source, count in available.items()}
        if full else allocate(target_real, REAL_WEIGHTS, available)
    )
    sampled_real = sample_real(real, quotas, rng)
    for group in sampled_real:
        for name, part in zip(split_names, split_group(group, fractions, rng)):
            parts[name].append(part)

    used_real_paths = (
        set(pd.concat(sampled_real, ignore_index=True).path)
        if sampled_real else set()
    )

    out = {}
    for name, groups in parts.items():
        if not groups:
            raise ValueError(f"No rows were generated for the {name} split")
        out[name] = pd.concat(groups, ignore_index=True).sample(
            frac=1, random_state=seed
        )[OUTPUT_COLUMNS].reset_index(drop=True)

    if unseen:
        unseen_fake = []
        for _, group in df[(df.label == 1) & df.source.isin(unseen)].groupby("generator", sort=True):
            unseen_fake.append(group.sample(
                min(cap_per_unseen_generator, len(group)),
                random_state=int(rng.randint(0, 2**32 - 1)),
            ))
        if not unseen_fake:
            raise ValueError(f"No images found for the held-out generators: {sorted(unseen)}")

        real_left = real[~real.path.isin(used_real_paths)]
        available_left = real_left.groupby("source").size().to_dict()
        unseen_quotas = allocate(
            sum(map(len, unseen_fake)), REAL_WEIGHTS, available_left
        )
        unseen_real = sample_real(real_left, unseen_quotas, rng)
        unseen_groups = unseen_fake + unseen_real
        out["test_unseen"] = pd.concat(unseen_groups, ignore_index=True).sample(
            frac=1, random_state=seed
        )[OUTPUT_COLUMNS].reset_index(drop=True)
    else:
        unseen_quotas = None

    # Check leakage before publishing any split files.
    for index, first in enumerate(out):
        for second in list(out)[index + 1:]:
            overlap = set(out[first].path) & set(out[second].path)
            if overlap:
                raise ValueError(f"Image paths overlap between {first} and {second}")
    leaked = set(out["train"].generator) & unseen
    if leaked:
        raise ValueError(f"Held-out generators leaked into train: {sorted(leaked)}")

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in out.items():
        frame.to_csv(out_dir / f"{name}.csv", index=False)

    print(f"\nWrote to {out_dir}")
    for name, frame in out.items():
        print(f"{name:12s} {len(frame):7d}  AI={int(frame.label.sum()):6d}  "
              f"real={int((1 - frame.label).sum()):6d}")
    print("\nTrain generators:", out["train"].loc[out["train"].label == 1, "generator"].nunique())
    print(out["train"].groupby("generator").size().sort_values(ascending=False).to_string())
    print("\nReal quota per source:", quotas)
    if unseen_quotas is not None:
        print("Unseen real quota per source:", unseen_quotas)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-generators", action="store_true",
                        help="Split all generators across train/val/test_seen.")
    parser.add_argument("--full", action="store_true",
                        help="Use every image in a 95/5 train/validation split.")
    parser.add_argument("--raw-dir", default=str(PROJECT_ROOT / "data" / "raw"),
                        help="Directory containing one source folder with metadata.csv per dataset source.")
    parser.add_argument("--out-dir", default=None,
                        help="Output directory (default: data/splits, data/splits_all, or data/splits_full).")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed used for sampling and shuffling.")
    args = parser.parse_args(argv)
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be in the range [0, 2**32)")

    default_name = "splits_full" if args.full else "splits_all" if args.all_generators else "splits"
    out_dir = args.out_dir or str(PROJECT_ROOT / "data" / default_name)
    build_splits(args.raw_dir, out_dir, args.all_generators, args.full, args.seed)


if __name__ == "__main__":
    main()
