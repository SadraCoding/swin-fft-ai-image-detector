"""Build splits from ArtiFact generators.

Default mode: a fixed set of generators is held out entirely (test_unseen).
--all-generators mode: every generator (including the held-out four) is split
into train/val/test_seen, and no test_unseen file is produced.

Usage:
    python make_splits.py                      # default, 4 generators held out
    python make_splits.py --all-generators     # use all generators in train/val/test_seen
    python make_splits.py --all-generators --out-dir ~/project/data/splits_all
    python make_splits.py --full               # whole dataset: all generators, no caps, all real images

--full = --all-generators + no per-generator cap + every real image used (no class balancing),
        split 95/5 into train.csv and val.csv only (no test_seen, no test_unseen).

Outputs (in out dir): train.csv, val.csv, test_seen.csv, and test_unseen.csv (default mode only).
With --full: train.csv and val.csv only.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--all-generators", action="store_true",
                    help="Don't hold out any generator: split all of them across train/val/test_seen.")
parser.add_argument("--full", action="store_true",
                    help="Use the entire dataset: implies --all-generators, no per-generator cap, "
                         "and every real image (class balance is NOT enforced).")
parser.add_argument("--out-dir", default=None,
                    help="Output directory (default: data/splits, data/splits_all with --all-generators, "
                         "data/splits_full with --full).")
args = parser.parse_args()
if args.full:
    args.all_generators = True

ROOT = os.path.expanduser("~/project")
RAW = f"{ROOT}/data/raw"
OUT = args.out_dir or f"{ROOT}/data/" + ("splits_full" if args.full else
                                         "splits_all" if args.all_generators else "splits")
SEED = 42
DEFAULT_UNSEEN = {"glide", "latent_diffusion", "projected_gan", "star_gan"}
UNSEEN = set() if args.all_generators else DEFAULT_UNSEEN
CAP_PER_GEN = None if args.full else 16000   # None = no cap
CAP_PER_UNSEEN_GEN = 4000   # per unseen generator in test_unseen (adjust as needed)
FRACS = ({"train": 0.95, "val": 0.05, "test_seen": 0.0} if args.full   # --full: train + val only
         else {"train": 0.90, "val": 0.05, "test_seen": 0.05})
REAL_WEIGHTS = {"coco": .19, "imagenet": .19, "lsun": .19, "ffhq": .16, "celebahq": .09,
                "afhq": .07, "pro_gan": .05, "cycle_gan": .03, "landscape": .02, "metfaces": .01}
COLS = ["path", "label", "generator", "source"]

rng = np.random.RandomState(SEED)


def allocate(target, weights, avail):
    """Water-filling: proportional quotas, capped by availability, leftovers redistributed."""
    quota, active, remaining = {}, set(weights), target
    while active and remaining > 0:
        tw = sum(weights[k] for k in active)
        capped = [k for k in active if avail.get(k, 0) <= remaining * weights[k] / tw]
        if not capped:
            for k in active:
                quota[k] = int(remaining * weights[k] / tw)
            break
        for k in capped:
            quota[k] = avail.get(k, 0)
            remaining -= quota[k]
            active.discard(k)
    return quota


def split_group(g):
    g = g.iloc[rng.permutation(len(g))]
    n_val = int(len(g) * FRACS["val"])
    n_seen = int(len(g) * FRACS["test_seen"])
    return g.iloc[n_val + n_seen:], g.iloc[:n_val], g.iloc[n_val:n_val + n_seen]


def sample_real(pool, quota):
    """Sample real images per source according to quota; returns list of frames."""
    out = []
    for src, q in quota.items():
        out.append(pool[pool.source == src].sample(q, random_state=int(rng.randint(1e9))))
    return out


# --- load metadata -----------------------------------------------------------
frames = []
for f in glob.glob(f"{RAW}/*/metadata.csv"):
    d = pd.read_csv(f)
    d["source"] = os.path.basename(os.path.dirname(f))
    frames.append(d)
df = pd.concat(frames, ignore_index=True)
df["path"] = RAW + "/" + df["source"] + "/" + df["image_path"]
df["label"] = (df["target"] != 0).astype(int)            # 1 = AI, 0 = real
df["generator"] = np.where(df.label == 1, df["source"], "real")

print("Mode:", "FULL dataset (all generators, no caps, all real)" if args.full
      else "ALL generators in train/val/test_seen" if args.all_generators
      else f"holding out {sorted(UNSEEN)}")

# --- fake: seen generators -> train/val/test_seen ---------------------------------
fake = df[(df.label == 1) & ~df.source.isin(UNSEEN)]
parts = {"train": [], "val": []} if args.full else {"train": [], "val": [], "test_seen": []}
for gen, g in fake.groupby("generator"):
    if CAP_PER_GEN is not None:
        g = g.sample(min(CAP_PER_GEN, len(g)), random_state=int(rng.randint(1e9)))
    for name, part in zip(parts, split_group(g)):
        parts[name].append(part)
n_fake = sum(len(p) for plist in parts.values() for p in plist)

# --- real: all sources, weighted, for train/val/test_seen -------------------------
real = df[df.label == 0]
avail = real.groupby("source").size().to_dict()
quota = dict(avail) if args.full else allocate(n_fake, REAL_WEIGHTS, avail)   # --full: every real image
used_real = []
for src, g in zip(quota, sample_real(real, quota)):
    used_real.append(g)
    for name, part in zip(parts, split_group(g)):
        parts[name].append(part)
used_real_paths = set(pd.concat(used_real).path)

# --- unseen test: unseen generators + real images not used above ------------------
quota_unseen = None
unseen_df = None
if UNSEEN:
    unseen_fake = []
    for gen, g in df[(df.label == 1) & df.source.isin(UNSEEN)].groupby("generator"):
        unseen_fake.append(g.sample(min(CAP_PER_UNSEEN_GEN, len(g)), random_state=int(rng.randint(1e9))))
    unseen_fake = pd.concat(unseen_fake)

    real_left = real[~real.path.isin(used_real_paths)]
    avail_left = real_left.groupby("source").size().to_dict()
    quota_unseen = allocate(len(unseen_fake), REAL_WEIGHTS, avail_left)
    unseen_real = pd.concat(sample_real(real_left, quota_unseen))
    unseen_df = pd.concat([unseen_fake, unseen_real]).sample(frac=1, random_state=SEED)[COLS]

# --- write -----------------------------------------------------------------------
os.makedirs(OUT, exist_ok=True)
out = {k: pd.concat(v).sample(frac=1, random_state=SEED)[COLS] for k, v in parts.items()}
if unseen_df is not None:
    out["test_unseen"] = unseen_df
for name, d in out.items():
    d.to_csv(f"{OUT}/{name}.csv", index=False)

# --- sanity checks ---------------------------------------------------------------
names = list(out)
for i, a in enumerate(names):
    for b in names[i + 1:]:
        assert not set(out[a].path) & set(out[b].path), f"overlap {a}/{b}"
assert not set(out["train"].generator) & UNSEEN, "unseen generator leaked into train"

print(f"\nWrote to {OUT}")
for name, d in out.items():
    print(f"{name:12s} {len(d):7d}  AI={int(d.label.sum()):6d}  real={int((1 - d.label).sum()):6d}")
print("\nTrain generators:", out["train"][out["train"].label == 1].generator.nunique())
print(out["train"].groupby(["generator"]).size().sort_values(ascending=False).to_string())
print("\nReal quota per source:", quota)
if quota_unseen is not None:
    print("Unseen real quota per source:", quota_unseen)