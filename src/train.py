"""Fine-tune Swin with an optional frequency (FFT) branch.

All training settings live in the CONFIG block near the top of this file.
Edit them there, or override any of them from the command line, e.g.:
  python train.py --epochs 5 --lr 2e-5 --run_name exp2

Ablation switches:
  USE_FREQUENCY = False  (or --no_frequency)   Swin only
  FREQ_INPUT = "resized"                       FFT of the 224x224 bicubic-resized image
  FREQ_INPUT = "native"                        FFT of the original 200x200 image

Training on the full splits (make_splits.py --full: only train.csv + val.csv):
  python train.py --splits_dir data/splits_full --run_name full --class_weight
  - No test file is needed: with TEST_SPLIT="auto" the final test step is skipped if
    neither test_unseen.csv nor test_seen.csv exists.
  - --class_weight   weight the loss by inverse class frequency (use if AI/real are imbalanced)
  - --resume         continue an interrupted run from <out_dir>/resume.pt (saved every epoch)
  - Unreadable images are skipped automatically.

The best checkpoint (by val AUC) is saved Hugging Face style in <out_dir>/best/:
  model.safetensors, config.json, preprocessor_config.json
The final-epoch model is also saved in <out_dir>/last/ (handy when there is no test set).

Single-file layout (no package): this file also holds everything shared by the other scripts
(settings, paths, model, checkpoint I/O, dataset, split helpers). calibration.py and detect.py
import from it, so keep these four source files in one folder.
"""
import argparse
from contextlib import nullcontext
import hashlib
import json
import os
import platform
import random
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
from PIL import Image
from safetensors.torch import load_file, save_file
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from transformers import AutoConfig, AutoModelForImageClassification

__version__ = "1.1.0"

# ============================================================================
# CONFIG  -- change the values here (command-line flags override them)
# ============================================================================
# --- run ---
PROJECT_ROOT = Path(os.environ.get("TRUSTCHECK_HOME", Path(__file__).resolve().parents[1])).expanduser()
RUN_NAME = "full"              # output folder: <project>/outputs/<RUN_NAME>
SEED = 42

# --- model variant ---
USE_FREQUENCY = True           # False = Swin only (ablation)
FREQ_INPUT = "resized"         # "resized" (224x224) or "native" (200x200)
FREQ_DIM = 128                 # size of the FFT branch output vector
DROPOUT = 0.1                  # dropout before the classification head

# --- training ---
EPOCHS = 3
BATCH_SIZE = 32
LR = 1e-5                      # learning rate of the Swin backbone
HEAD_LR = 1e-4                 # learning rate of the head and the FFT branch
WEIGHT_DECAY = 0.05
WARMUP_FRACTION = 0.05         # fraction of total steps used for LR warmup
GRAD_CLIP = 1.0                # max gradient norm

# --- data / evaluation ---
EVAL_BATCH_SIZE = 64           # batch size for val and test
NUM_WORKERS = 8
MAX_TRAIN = 0                  # smoke test: use only N train images (0 = all)
SPLITS_DIR = str(PROJECT_ROOT / "data" / "splits_all")
TEST_SPLIT = "auto"            # "auto", "test_unseen" or "test_seen"
CLASS_WEIGHT = False           # True = inverse-frequency loss weights (imbalanced data)

# --- which trained run detect.py / calibration.py use by default ---
RUN = "full"                   # folder in <project>/outputs/ ("" = outputs/ itself; without --run, falls back to another run)
# ============================================================================

AI_IDX = 0  # logit index 0 = AI-generated, 1 = real (same as the base model)
HOME = str(PROJECT_ROOT)
BASE = f"{HOME}/base_model"
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
NATIVE_SIZE = 200
SWIN_DIM = 1024
OUTPUTS = f"{HOME}/outputs"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PACKAGED_RUN = os.path.abspath(os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                            "swin-fft-ai-image-detector"))


def select_device(requested="auto"):
    """Resolve an inference device, failing clearly when CUDA was explicitly requested but unavailable."""
    if requested == "auto":
        return DEVICE
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA was requested ({requested}), but this PyTorch installation has no available CUDA device.")
    return str(device)


def model_device(model):
    return str(next(model.parameters()).device)


def inference_context(device):
    """Use the existing reduced-precision path on CUDA and stable float32 inference on CPU."""
    if torch.device(device).type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def inference_batch_size(device):
    return 32 if torch.device(device).type == "cuda" else 4


# ============================================================================
# Locating trained runs
# ============================================================================
def run_dir(run):
    if os.path.isabs(run) or os.path.isdir(run):
        return os.path.abspath(run)
    return os.path.join(OUTPUTS, run) if run else OUTPUTS


def has_checkpoint(run):
    d = run_dir(run)
    return os.path.exists(f"{d}/best/model.safetensors") or os.path.exists(f"{d}/best.pt")


def resolve_run(run, strict=False):
    """Use the requested run if it has a checkpoint. If not: stop when strict, else pick the best candidate."""
    if has_checkpoint(run):
        return run
    if strict:
        sys.exit(f"No trained model found for run '{run}' in {OUTPUTS}.")
    names = [""] + (sorted(d for d in os.listdir(OUTPUTS) if os.path.isdir(os.path.join(OUTPUTS, d)))
                    if os.path.isdir(OUTPUTS) else [])
    cands = [c for c in names if c != "explain" and has_checkpoint(c)]
    if not cands:
        if has_checkpoint(PACKAGED_RUN):
            print(f"Note: no trained model found in {OUTPUTS}. Using bundled model at {PACKAGED_RUN}.")
            return PACKAGED_RUN
        sys.exit(f"No trained model found in {OUTPUTS}. Train one with train.py first.")
    chosen = max(cands, key=lambda c: (os.path.exists(f"{run_dir(c)}/calibration.json"),
                                       os.path.getmtime(run_dir(c))))
    print(f"Note: no trained model found for run '{run}'. Using '{chosen or 'outputs/'}' instead.")
    return chosen

# ============================================================================
# Model: Swin backbone with an optional frequency (FFT) branch
# ============================================================================
class FFTBranch(nn.Module):
    """Gray image -> windowed 2D FFT -> log-magnitude -> small CNN -> 128-d vector."""

    def __init__(self, out_dim=FREQ_DIM):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
            )

        self.cnn = nn.Sequential(block(1, 32), block(32, 64), block(64, 128), block(128, out_dim))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self._windows = {}

    def _window(self, h, w, device):
        key = (h, w, str(device))
        if key not in self._windows:
            wh = torch.hann_window(h, periodic=False, device=device)
            ww = torch.hann_window(w, periodic=False, device=device)
            self._windows[key] = (wh[:, None] * ww[None, :])[None, None]
        return self._windows[key]

    @torch.no_grad()
    def spectrum(self, gray):
        """(B,1,H,W) in [0,1] -> normalized log-magnitude spectrum, float32."""
        with torch.autocast(device_type=gray.device.type, enabled=False):
            x = gray.float()
            x = x - x.mean(dim=(-2, -1), keepdim=True)          # remove DC offset
            x = x * self._window(x.shape[-2], x.shape[-1], x.device)  # Hann window
            f = torch.fft.fftshift(torch.fft.fft2(x), dim=(-2, -1))
            s = torch.log1p(f.abs())
            s = (s - s.mean(dim=(-2, -1), keepdim=True)) / (s.std(dim=(-2, -1), keepdim=True) + 1e-6)
        return s

    def forward(self, gray):
        return self.pool(self.cnn(self.spectrum(gray))).flatten(1)


class Detector(nn.Module):
    def __init__(self, use_freq, config=None):
        super().__init__()
        if config is not None:
            # Build only the architecture (random init); trained weights are loaded afterwards,
            # so the pretrained base_model folder is not needed.
            base = AutoModelForImageClassification.from_config(config)
        else:
            base = AutoModelForImageClassification.from_pretrained(BASE)
        self.swin = base.swin  # pretrained backbone; the old classifier is discarded
        self.use_freq = use_freq
        self.freq = FFTBranch() if use_freq else None
        in_dim = SWIN_DIM + (FREQ_DIM if use_freq else 0)
        self.dropout = nn.Dropout(DROPOUT)
        self.head = nn.Linear(in_dim, 2)  # same head type for every ablation variant

    def forward(self, x_swin, x_freq):
        feats = self.swin(pixel_values=x_swin).pooler_output
        if self.use_freq:
            feats = torch.cat([feats, self.freq(x_freq).to(feats.dtype)], dim=1)
        return self.head(self.dropout(feats))

# ============================================================================
# Checkpoint I/O (safetensors, Hugging Face layout)
# ============================================================================
# For the swin-only variant the keys are renamed head.* <-> classifier.* so the
# saved folder loads directly with AutoModelForImageClassification.from_pretrained.
# The hybrid variant has an extra FFT branch, so it keeps its own key names and
# must be loaded back through the Detector class in this file.
def to_saved_keys(sd, use_freq):
    if use_freq:
        return sd
    return {("classifier." + k[5:] if k.startswith("head.") else k): v for k, v in sd.items()}


def from_saved_keys(sd, use_freq):
    if use_freq:
        return sd
    return {("head." + k[11:] if k.startswith("classifier.") else k): v for k, v in sd.items()}


def save_checkpoint(model, use_freq, freq_input, ckpt_dir):
    os.makedirs(ckpt_dir, exist_ok=True)
    sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(to_saved_keys(sd, use_freq), f"{ckpt_dir}/model.safetensors", metadata={"format": "pt"})

    cfg = AutoConfig.from_pretrained(BASE)
    if use_freq:
        cfg.architectures = ["SwinFFTDetector"]
        cfg.use_frequency = True
        cfg.freq_input = freq_input
    cfg.save_pretrained(ckpt_dir)  # writes config.json

    prep = f"{BASE}/preprocessor_config.json"
    if os.path.exists(prep):
        shutil.copy(prep, f"{ckpt_dir}/preprocessor_config.json")


def load_checkpoint(model, use_freq, ckpt_dir, device=None):
    sd = load_file(f"{ckpt_dir}/model.safetensors", device=device or model_device(model))
    model.load_state_dict(from_saved_keys(sd, use_freq))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_resume(state, path):
    """Atomic save: an interruption cannot leave a half-written resume file."""
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)

# ============================================================================
# Loading a trained model (used by calibration.py and detect.py)
# ============================================================================
def load_model(run=RUN, device=None):
    """Load best/model.safetensors (or legacy best.pt). model.meta = {"use_freq", "freq_input"}."""
    device = select_device(DEVICE if device is None else device)
    d = run_dir(run)
    st, legacy = f"{d}/best/model.safetensors", f"{d}/best.pt"
    if os.path.exists(st):
        cfg = {}
        if os.path.exists(f"{d}/best/config.json"):
            with open(f"{d}/best/config.json") as fh:
                cfg = json.load(fh)
        use_freq = bool(cfg.get("use_frequency", False))
        meta = {"use_freq": use_freq, "freq_input": cfg.get("freq_input", "resized")}
        # Architecture comes from best/config.json, so base_model/ is not needed.
        # Falls back to base_model/ only if that file is missing.
        arch = AutoConfig.from_pretrained(f"{d}/best") if os.path.exists(f"{d}/best/config.json") else None
        model = Detector(use_freq, config=arch).to(device).eval()
        model.load_state_dict(from_saved_keys(load_file(st, device=device), use_freq))
    elif os.path.exists(legacy):
        meta = {"use_freq": False, "freq_input": "resized"}
        if os.path.exists(f"{d}/run_info.json"):          # legacy runs record their settings here
            with open(f"{d}/run_info.json") as fh:
                args = json.load(fh)["args"]
            meta = {"use_freq": not args["no_frequency"], "freq_input": args["freq_input"]}
        model = Detector(meta["use_freq"]).to(device).eval()
        model.load_state_dict(torch.load(legacy, map_location=device, weights_only=True))
    else:
        sys.exit(f"no checkpoint found in {d} (looked for {st} and {legacy})")
    model.meta = meta
    return model

# ============================================================================
# Dataset (shared by training and calibration)
# ============================================================================
class ImageCsvDataset(Dataset):
    """Returns (swin_input, freq_input, target). Shared by training and inference."""

    def __init__(self, df, train, use_freq, freq_input):
        self.df = df.reset_index(drop=True)
        self.train = train
        self.use_freq = use_freq
        self.freq_input = freq_input
        self.resize = T.Resize((224, 224), interpolation=T.InterpolationMode.BICUBIC)
        self.norm = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])
        self.native_crop = T.CenterCrop(NATIVE_SIZE)  # fixed crop, never a resize

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        # Evaluation must stay row-aligned with the labels: never substitute another picture.
        # (Unreadable val/test files are removed beforehand by splits.drop_unreadable.)
        if not self.train:
            return self._load(i)
        # Training: a corrupt file must not kill a multi-hour run, so try the next images.
        n = len(self.df)
        for attempt in range(10):
            j = (i + attempt) % n
            try:
                return self._load(j)
            except Exception as e:
                print(f"warning: skipping unreadable image {self.df.path[j]}: {e}", flush=True)
        raise RuntimeError(f"10 unreadable images in a row starting at index {i}")

    def _load(self, i):
        img = Image.open(self.df.path[i]).convert("RGB")
        if self.train and random.random() < 0.5:  # same flip for both branches
            img = img.transpose(Image.FLIP_LEFT_RIGHT)

        resized = self.resize(img)
        x_swin = self.norm(resized)

        if not self.use_freq:
            x_freq = torch.zeros(1, 1, 1)  # placeholder, never used
        elif self.freq_input == "resized":
            x_freq = T.functional.to_tensor(resized.convert("L"))
        else:  # native
            x_freq = T.functional.to_tensor(self.native_crop(img).convert("L"))

        target = 1 - int(self.df.label[i])  # CSV: 1=AI -> model index 0
        return x_swin, x_freq, target

# ============================================================================
# Split-folder helpers
# ============================================================================
def find_test_split(splits_dir, requested="auto"):
    """Name of the test split ('test_unseen' / 'test_seen'), or None if there is none."""
    if requested != "auto":
        return requested
    return next((n for n in ("test_unseen", "test_seen")
                 if os.path.exists(f"{splits_dir}/{n}.csv")), None)


def _read_error(path):
    try:
        with Image.open(path) as img:
            img.convert("RGB")  # full decode, so truncated files are caught too
    except Exception as e:  # noqa: BLE001
        return str(e)
    return None


def drop_unreadable(df, name, workers=8):
    """Remove unreadable rows BEFORE evaluation, so every score stays aligned with its own label."""
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        errors = list(pool.map(_read_error, df.path))
    for path, err in zip(df.path, errors):
        if err is not None:
            print(f"warning: {name}: removing unreadable image {path}: {err}", flush=True)
    good = df[[e is None for e in errors]].reset_index(drop=True)
    if len(good) == 0:
        raise RuntimeError(f"{name}: no readable images")
    if len(good) < len(df):
        print(f"{name}: removed {len(df) - len(good)} of {len(df)} rows")
    return good

# ============================================================================
# Metrics and prediction
# ============================================================================
def metrics(labels, scores):
    fpr, tpr, _ = roc_curve(labels, scores)
    return {
        "auc": float(roc_auc_score(labels, scores)),
        "ap": float(average_precision_score(labels, scores)),
        "acc@0.5": float(((scores > 0.5) == labels).mean()),
        "tpr@1%fpr": float(np.interp(0.01, fpr, tpr)),
    }


@torch.no_grad()
def predict(model, loader):
    """Return P(AI) for every image, in loader order."""
    model.eval()
    device = model_device(model)
    scores = []
    for x, f, _ in loader:
        with inference_context(device):
            logits = model(x.to(device, non_blocking=True), f.to(device, non_blocking=True))
        scores += logits.float().softmax(-1)[:, AI_IDX].cpu().tolist()
    return np.array(scores)

# ============================================================================
# Training
# ============================================================================
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    # Defaults come from the CONFIG block at the top; flags override them.
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", default=RUN_NAME)
    ap.add_argument("--no_frequency", action="store_true", default=not USE_FREQUENCY,
                    help="Swin only (ablation)")
    ap.add_argument("--frequency", dest="no_frequency", action="store_false",
                    help="force the FFT branch on")
    ap.add_argument("--freq_input", choices=["resized", "native"], default=FREQ_INPUT)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    ap.add_argument("--eval_batch_size", type=int, default=EVAL_BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=LR, help="Swin backbone")
    ap.add_argument("--head_lr", type=float, default=HEAD_LR, help="head and FFT branch")
    ap.add_argument("--weight_decay", type=float, default=WEIGHT_DECAY)
    ap.add_argument("--warmup_fraction", type=float, default=WARMUP_FRACTION)
    ap.add_argument("--grad_clip", type=float, default=GRAD_CLIP)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--max_train", type=int, default=MAX_TRAIN, help="smoke test: use N train images")
    ap.add_argument("--num_workers", type=int, default=NUM_WORKERS)
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                    help="training device (default: CUDA when available, otherwise CPU)")
    ap.add_argument("--splits_dir", default=SPLITS_DIR,
                    help="folder with train/val/test csv files (e.g. ~/project/data/splits_all)")
    ap.add_argument("--test_split", choices=["auto", "test_unseen", "test_seen"], default=TEST_SPLIT,
                    help="auto = test_unseen.csv if it exists, else test_seen.csv, else no test step")
    ap.add_argument("--class_weight", action="store_true", default=CLASS_WEIGHT,
                    help="weight the loss by inverse class frequency (for imbalanced AI/real data)")
    ap.add_argument("--resume", action="store_true",
                    help="continue an interrupted run from <out_dir>/resume.pt (saved every epoch)")
    args = ap.parse_args()

    use_freq = not args.no_frequency
    for name in ("epochs", "batch_size", "eval_batch_size"):
        if getattr(args, name) < 1:
            ap.error(f"--{name.replace('_', '-')} must be at least 1")
    if args.max_train < 0:
        ap.error("--max_train cannot be negative")
    if args.num_workers < 0:
        ap.error("--num_workers cannot be negative")
    if args.grad_clip <= 0:
        ap.error("--grad_clip must be greater than 0")
    if not 0 <= args.warmup_fraction < 1:
        ap.error("--warmup_fraction must be in the range [0, 1)")
    if min(args.lr, args.head_lr) <= 0 or args.weight_decay < 0:
        ap.error("learning rates must be positive and weight decay cannot be negative")

    device = select_device(args.device)
    set_seed(args.seed)
    out_dir = f"{HOME}/outputs/{args.run_name}"
    os.makedirs(out_dir, exist_ok=True)

    splits_dir = os.path.expanduser(args.splits_dir)
    test_name = find_test_split(splits_dir, args.test_split)
    print(f"splits: {splits_dir} | test set: {test_name or 'none (train/val only)'}")
    print("settings:", {k: v for k, v in vars(args).items()})

    train_df = pd.read_csv(f"{splits_dir}/train.csv")
    val_df = pd.read_csv(f"{splits_dir}/val.csv")
    test_df = pd.read_csv(f"{splits_dir}/{test_name}.csv") if test_name else None
    if args.max_train:
        train_df = train_df.sample(min(args.max_train, len(train_df)), random_state=args.seed)
        val_limit = max(1, args.max_train // 4)
        val_df = val_df.sample(min(len(val_df), val_limit), random_state=args.seed)
    val_df = drop_unreadable(val_df, "val", args.num_workers)
    if test_df is not None:
        test_df = drop_unreadable(test_df, test_name, args.num_workers)
    if train_df.empty:
        ap.error("the training split contains no rows")
    if val_df.empty:
        ap.error("the validation split contains no rows")

    def make_ds(df, train):
        return ImageCsvDataset(df, train, use_freq, args.freq_input)

    g = torch.Generator()
    g.manual_seed(args.seed)
    kw = dict(num_workers=args.num_workers, pin_memory=torch.device(device).type == "cuda")
    train_loader = DataLoader(make_ds(train_df, True), batch_size=args.batch_size,
                              shuffle=True, drop_last=False, generator=g, **kw)
    val_loader = DataLoader(make_ds(val_df, False), batch_size=args.eval_batch_size, **kw)
    test_loader = (DataLoader(make_ds(test_df, False), batch_size=args.eval_batch_size, **kw)
                   if test_df is not None else None)

    class_w = None
    if args.class_weight:  # index 0 = AI, 1 = real (model convention)
        n_ai = int((train_df.label == 1).sum())
        n_real = len(train_df) - n_ai
        if not n_ai or not n_real:
            ap.error("--class_weight requires both AI and real images in the training split")
        class_w = torch.tensor([len(train_df) / (2 * n_ai), len(train_df) / (2 * n_real)],
                              device=device)
        print(f"class weights (AI, real): {class_w.tolist()}  [train AI={n_ai} real={n_real}]")

    model = Detector(use_freq).to(device)
    n_freq = sum(p.numel() for p in model.freq.parameters()) if use_freq else 0
    print(f"variant: {'hybrid-' + args.freq_input if use_freq else 'swin-only'} | "
          f"freq-branch params: {n_freq / 1e3:.0f}K")

    body = list(model.swin.parameters())
    new = [p for n, p in model.named_parameters() if not n.startswith("swin.")]
    optim = torch.optim.AdamW(
        [{"params": body, "lr": args.lr}, {"params": new, "lr": args.head_lr}],
        weight_decay=args.weight_decay,
    )
    base_lrs = [args.lr, args.head_lr]
    total_steps = args.epochs * len(train_loader)
    warmup = max(1, int(args.warmup_fraction * total_steps))

    def set_lr(step):
        scale = (step + 1) / warmup if step < warmup else \
            0.5 * (1 + np.cos(np.pi * (step - warmup) / max(1, total_steps - warmup)))
        for grp, base in zip(optim.param_groups, base_lrs):
            grp["lr"] = base * scale

    history, best_auc, step = [], -1.0, 0
    ckpt_dir = f"{out_dir}/best"
    ckpt = f"{ckpt_dir}/model.safetensors"
    resume_path = f"{out_dir}/resume.pt"
    start_epoch = 0
    if args.resume:
        if os.path.exists(resume_path):
            st = torch.load(resume_path, map_location=device)
            model.load_state_dict(st["model"])
            optim.load_state_dict(st["optim"])
            start_epoch, step = st["epoch"], st["step"]
            best_auc, history = st["best_auc"], st["history"]
            print(f"resumed from {resume_path}: starting at epoch {start_epoch + 1}")
        else:
            print(f"--resume given but {resume_path} not found: starting from scratch")
    t0 = time.time()
    for epoch in range(start_epoch, args.epochs):
        model.train()
        running = 0.0
        for i, (x, f, y) in enumerate(train_loader):
            set_lr(step)
            x = x.to(device, non_blocking=True)
            f = f.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with inference_context(device):
                logits = model(x, f)
            loss = F.cross_entropy(logits.float(), y, weight=class_w)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optim.step()
            step += 1
            running += loss.item()
            if (i + 1) % 100 == 0:
                print(f"epoch {epoch + 1} step {i + 1}/{len(train_loader)} loss {running / (i + 1):.4f}")

        val_scores = predict(model, val_loader)
        val_m = metrics(val_df.label.values, val_scores)
        history.append({"epoch": epoch + 1, "train_loss": running / len(train_loader), **val_m})
        print(f"[epoch {epoch + 1}] val: {val_m}")
        if val_m["auc"] > best_auc:  # model selection on val AUC only
            best_auc = val_m["auc"]
            save_checkpoint(model, use_freq, args.freq_input, ckpt_dir)
            print("  saved new best checkpoint")
        # end-of-epoch state so an interrupted run can continue with --resume
        save_resume({"model": model.state_dict(), "optim": optim.state_dict(), "epoch": epoch + 1,
                     "step": step, "best_auc": best_auc, "history": history}, resume_path)

    # Final-epoch model (useful when there is no test set to pick by)
    save_checkpoint(model, use_freq, args.freq_input, f"{out_dir}/last")

    # Final report with the best checkpoint (skipped when the splits have no test file)
    test_m, per_gen = None, {}
    if test_loader is not None:
        best = Detector(use_freq).to(device)
        load_checkpoint(best, use_freq, ckpt_dir, device=device)
        test_scores = predict(best, test_loader)
        test_df = test_df.copy()
        test_df["score"] = test_scores
        test_df.to_csv(f"{out_dir}/test_scores.csv", index=False)
        test_m = metrics(test_df.label.values, test_scores)
        print(f"\nTEST ({test_name}):", test_m)

        real = test_df[test_df.label == 0]
        for gen in test_df[test_df.label == 1].generator.unique():
            sub = pd.concat([test_df[test_df.generator == gen], real])
            per_gen[gen] = float(roc_auc_score(sub.label, sub.score))
            print(f"  {gen:18s} {per_gen[gen]:.4f}")
    else:
        print("\nNo test file in the splits folder: skipped the test step. "
              f"Use {ckpt_dir} (best val AUC {best_auc:.4f}) or {out_dir}/last.")

    run_info = {
        "args": vars(args),
        "config": {"DROPOUT": DROPOUT, "FREQ_DIM": FREQ_DIM},
        "variant": f"hybrid-{args.freq_input}" if use_freq else "swin-only",
        "freq_branch_params": n_freq,
        "best_val_auc": best_auc,
        "splits_dir": splits_dir,
        "test_split": test_name,
        "history": history,
        "test": test_m,
        "test_per_generator_auc": per_gen,
        "train_minutes": (time.time() - t0) / 60,
        "checkpoint_sha256": sha256(ckpt),
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                     "python": platform.python_version()},
        "device": device,
        "gpu": torch.cuda.get_device_name(0) if torch.device(device).type == "cuda" else None,
        "label_convention": "csv: 1=AI,0=real; logits: index0=AI,index1=real; AI_IDX=0",
    }
    with open(f"{out_dir}/run_info.json", "w") as fh:
        json.dump(run_info, fh, indent=2)
    print("Saved:", out_dir)



if __name__ == "__main__":
    main()
