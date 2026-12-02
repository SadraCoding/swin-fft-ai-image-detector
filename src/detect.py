"""AI-image detector + calibration (single-file command-line entry point).

Tells you if a picture looks REAL or AI-GENERATED, how sure it is (with REAL, measured percentages),
and WHY. Keep this file in src/ next to train.py and calibration.py (it imports from both).

  DETECT
    python src/detect.py photo.jpg                 # plain-language answer + research-style figure
    python src/detect.py photo.jpg --show          # also open the figure
    python src/detect.py folder/ --fast            # short one-line answers (much quicker)
    python src/detect.py photo.jpg --technical     # add a block with all the numbers
    python src/detect.py photo.jpg --prior 0.1     # "about 10% of the pictures I check are AI"
    python src/detect.py a.jpg b.png --csv outputs/results.csv --json outputs/results.json
    python src/detect.py photo.jpg --pdf           # also save the figure as a vector PDF

  CALIBRATE (needs the data splits; run once per trained model, writes calibration.json)
    python src/detect.py calibrate --run swin_only_s42     # or: python src/calibration.py --run swin_only_s42

WHAT "REAL PERCENTAGES" MEANS HERE
  * Temperature T is fit on VAL only, so P(AI) is a calibrated probability, not a raw softmax.
  * Nothing is capped or rounded to look safer: very extreme values are shown as ">99.9%" / "<0.1%".
  * Each answer also quotes the measured fact behind it: "of N validation pictures that scored like this
    one, K were AI" (equal-count score bins stored in calibration.json).
  * The "how much to trust me" notes are computed from the unseen-generator TEST run, never hardcoded.
  * --prior lets you correct the percentage for how common AI pictures are in YOUR pictures (Bayes shift).

Library use: load_model(), load_calibration(), margins(), analyze(), quick_check()
"""
import argparse
import hashlib
import json
import os
import random
import sys
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.patches import Rectangle
from PIL import Image
from scipy.ndimage import gaussian_filter, laplace
from torchvision import transforms as T
from torchvision.transforms import functional as TF

from calibration import (SURE_P, calibrated_p_ai, confidence, disagrees, empirical_bin, get_calibration,
                         load_calibration, neutral_z, trust_notes, verdict_from_margin)
from train import (AI_IDX, MEAN, OUTPUTS, RUN, STD, inference_batch_size, inference_context,
                   load_model, model_device, resolve_run, run_dir)

# --- inference / explanation settings ---
OUT = f"{OUTPUTS}/explain"
TOP_K = 3                  # important regions described per image
FIG_DPI = 200
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
GRID = 5                   # picture is cut into GRID x GRID squares, hidden one at a time
SIZE = 200                 # model input crop (shorter side resized to 200 first)
MIN_EFFECT = 0.3           # a square is reported only if hiding it changes the score by this much...
REL_EFFECT = 0.25          # ...and by this fraction of the strongest square's effect
PSD_BINS = 32
CELL = SIZE // GRID
ROWS = ["top", "upper", "middle", "lower", "bottom"]
COLS = ["left", "center-left", "center", "center-right", "right"]
PLAIN_ROW = ["at the top", "in the upper part", "in the middle", "in the lower part", "at the bottom"]
PLAIN_COL = ["on the left", "left of center", "in the center", "right of center", "on the right"]
RED, BLUE = "#c0392b", "#3b6fb6"


# ============================================================================
# Image preparation (detection pipeline)
# ============================================================================
norm = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])
resize = T.Resize((224, 224), interpolation=T.InterpolationMode.BICUBIC)


def load_image(path):
    """Resize shorter side to 200, then fixed center crop to 200x200."""
    img = Image.open(path).convert("RGB")
    w, h = img.size
    s = SIZE / min(w, h)
    img = img.resize((max(SIZE, round(w * s)), max(SIZE, round(h * s))), Image.BICUBIC)
    left, top = (img.width - SIZE) // 2, (img.height - SIZE) // 2
    return img.crop((left, top, left + SIZE, top + SIZE))

# ============================================================================
# Scoring pictures
# ============================================================================
@torch.no_grad()
def margins(model, imgs, batch=None):
    """Raw model score z = logit_AI - logit_real for each PIL image (z > 0 leans AI)."""
    meta = getattr(model, "meta", {"use_freq": False, "freq_input": "resized"})
    device = model_device(model)
    batch = batch or inference_batch_size(device)
    out = []
    for i in range(0, len(imgs), batch):
        chunk = imgs[i:i + batch]
        x = torch.stack([norm(resize(im)) for im in chunk]).to(device)
        if meta["use_freq"]:
            prep = resize if meta["freq_input"] == "resized" else T.CenterCrop(SIZE)
            f = torch.stack([TF.to_tensor(prep(im).convert("L")) for im in chunk]).to(device)
        else:
            f = torch.zeros(len(x), 1, 1, 1, device=device)
        with inference_context(device):
            logits = model(x, f).float()
        out.append((logits[:, AI_IDX] - logits[:, 1 - AI_IDX]).cpu().numpy())
    return np.concatenate(out)


def occlusion_effects(model, img):
    """Returns (z_full, effect[GRID, GRID], z_mirrored); effect > 0 means the square pushes toward 'AI'."""
    variants = [img, img.transpose(Image.FLIP_LEFT_RIGHT)]
    variants += [cover(img, [(r, c)]) for r in range(GRID) for c in range(GRID)]
    z = margins(model, variants)
    return float(z[0]), (z[0] - z[2:]).reshape(GRID, GRID), float(z[1])

# ============================================================================
# Measurements and manipulations of a picture
# ============================================================================
def cover(img, regions):
    """Copy of img with the given (row, col, ...) grid squares painted with the mean color."""
    fill = tuple(int(v) for v in np.asarray(img).reshape(-1, 3).mean(0))
    v = img.copy()
    for r, c, *_ in regions:
        v.paste(fill, (c * CELL, r * CELL, (c + 1) * CELL, (r + 1) * CELL))
    return v


def find_regions(eff, z, top_k):
    """The squares that supported the verdict the most, strongest first."""
    support = (1 if z >= 0 else -1) * eff
    thr = max(MIN_EFFECT, REL_EFFECT * float(support.max()))
    order = np.dstack(np.unravel_index(np.argsort(-support.ravel()), support.shape))[0]
    return [(int(r), int(c), float(support[r, c])) for r, c in order[:top_k] if support[r, c] >= thr]


def gray(img):
    return np.asarray(img.convert("L"), dtype=np.float32)


def sharpness(g):
    return float(laplace(g).var())


def noise_level(g):
    return float((g - gaussian_filter(g, 1.0)).std())


def cell_stats(g):
    """{(row, col): (sharpness, noise)} for every grid square."""
    return {(r, c): (sharpness(cell := g[r * CELL:(r + 1) * CELL, c * CELL:(c + 1) * CELL]), noise_level(cell))
            for r in range(GRID) for c in range(GRID)}


def radial_psd(g):
    """Radially averaged power spectrum: (frequencies in cycles/pixel, log10 power)."""
    h, w = g.shape
    p = np.abs(np.fft.fftshift(np.fft.fft2((g - g.mean()) * np.outer(np.hanning(h), np.hanning(w))))) ** 2
    yy, xx = np.indices(p.shape)
    r = np.hypot(yy - h // 2, xx - w // 2) / h
    edges = np.linspace(0.02, 0.5, PSD_BINS + 1)
    idx = np.digitize(r.ravel(), edges) - 1
    out = np.array([p.ravel()[idx == k].mean() if np.any(idx == k) else np.nan for k in range(PSD_BINS)])
    return 0.5 * (edges[:-1] + edges[1:]), np.log10(out + 1e-9)


def picture_facts(img):
    """Brightness, contrast, colorfulness and edge density (all roughly 0..1)."""
    a = np.asarray(img, dtype=np.float32) / 255.0
    g = a.mean(2)
    rg, yb = a[..., 0] - a[..., 1], 0.5 * (a[..., 0] + a[..., 1]) - a[..., 2]
    color = float(np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean()))
    gy, gx = np.gradient(g)
    return float(g.mean()), float(g.std()), color, float((np.hypot(gx, gy) > 0.08).mean())

# ============================================================================
# Plain-language and technical text
# ============================================================================
LEGEND = """\
HOW THIS WORKS (in short)
  I look at a picture and tell you whether it seems to be a real photo or made by AI,
  how sure I am, and which parts of the picture made me think so.
  The saved figure is laid out like a figure in a research paper: your picture, a map of where
  I looked (red = made me think "AI-made", blue = "real"), close-ups of the key areas,
  a decision scale and a few robustness checks. A caption under it explains every panel.
  The percentages are calibrated on held-out pictures: when I say 80%, about 80 out of 100 such
  pictures really were AI-made in my tests. On brand-new AI generators I am less accurate (see the
  notes under each answer). I can be wrong, so treat my answer as a helpful opinion, not as proof.
  (Want the exact numbers? Run again with --technical.)
"""


def fmt_percent(p):
    """Honest percentage: one decimal, with '>99.9%' / '<0.1%' only where the value truly is that extreme."""
    pct = 100 * p
    return ">99.9%" if pct > 99.9 else "<0.1%" if pct < 0.1 else f"{pct:.1f}%"


def text_bar(p, width=30):
    n = int(round(min(1.0, max(0.0, p)) * width))
    return "#" * n + "-" * (width - n)


def plain_place(r, c):
    return "right in the center of the picture" if (r, c) == (2, 2) else f"{PLAIN_ROW[r]}, {PLAIN_COL[c]}"


def pick(rng, options):
    return options[rng.randrange(len(options))]


def para(text, indent="   ", width=76):
    return textwrap.fill(text, width=width, initial_indent=indent, subsequent_indent=indent)


def evidence_line(z, cal):
    """The measured fact behind the percentage, or '' if the model has no stored validation bins."""
    b, outside = empirical_bin(z, cal.get("bins"))
    if b is None:
        return ""
    n, k = b["n"], int(round(b["frac_ai"] * b["n"]))
    s = f"In my validation set, {k} of {n} pictures that scored like this one were AI-made ({k / n:.0%})."
    if outside:
        s += " This picture scores beyond anything in that set, so treat the percentage as an extrapolation."
    return s


def region_phrases(r, c, cells, rng):
    """Describe one square relative to the other squares of the same picture -> (plain, technical)."""
    sh, nz = cells[(r, c)]
    sh_rank = float(np.mean([v[0] < sh for v in cells.values()]))
    nz_rank = float(np.mean([v[1] < nz for v in cells.values()]))
    facts = []
    if sh_rank <= 0.12:
        facts.append(pick(rng, ["one of the smoothest areas of this picture",
                                "unusually smooth compared with the rest of the picture"]))
    elif sh_rank >= 0.88:
        facts.append(pick(rng, ["one of the most detailed areas of this picture",
                                "much more finely detailed than the rest of the picture"]))
    if nz_rank <= 0.12:
        facts.append(pick(rng, ["very clean, with little grain", "almost free of the tiny grain seen elsewhere"]))
    elif nz_rank >= 0.88:
        facts.append(pick(rng, ["one of the grainiest areas", "full of tiny grain compared with the rest"]))
    if facts:
        plain = pick(rng, ["This area is ", "Here the picture is ", "This spot is "]) + " and ".join(facts[:2]) + "."
    else:
        plain = pick(rng, ["Nothing stands out to the eye here, so I probably noticed a very fine pattern "
                           "that is hard to put into words.",
                           "To the eye this area looks ordinary; the clue is likely a subtle pattern "
                           "I cannot easily describe."])
    return plain, f"rank within image: sharpness {sh_rank * 100:.0f}% | grain {nz_rank * 100:.0f}%"


def context_sentence(img, rng):
    bright, contrast, color, edge = picture_facts(img)
    b = ("quite dark" if bright < 0.28 else "on the darker side" if bright < 0.45 else
         "evenly exposed" if bright < 0.65 else "bright" if bright < 0.8 else "very bright")
    k = "low in contrast" if contrast < 0.10 else "moderate in contrast" if contrast < 0.22 else "high in contrast"
    col = ("almost colorless" if color < 0.06 else "muted in color" if color < 0.15 else
           "fairly colorful" if color < 0.28 else "very colorful")
    e = ("mostly smooth surfaces" if edge < 0.04 else "a moderate amount of fine detail" if edge < 0.12
         else "a lot of fine edges and texture")
    s = f"{pick(rng, ['To the eye,', 'Looking at the picture itself,', 'As an image,'])} it is {b}, {k} and {col}, with {e}."
    if bright < 0.28 or bright >= 0.8 or edge < 0.04:
        s += " " + pick(rng, ["Pictures like this give me fewer clues, so I am a little more cautious with them.",
                              "Very dark, very bright or very smooth images hide many of the traces I look for."])
    return s


def evidence_sentence(eff, z, rng):
    sign = 1 if z >= 0 else -1
    pos = np.clip(sign * eff, 0, None)
    tot = float(pos.sum())
    other = "real" if sign == 1 else "AI-made"
    parts = []
    if tot > 0:
        top1, center = float(pos.max()) / tot, float(pos[1:4, 1:4].sum()) / tot
        if top1 >= 0.30:
            parts.append(pick(rng, ["One spot carried a large part of the decision.",
                                    "A single area did much of the work."]))
        elif top1 <= 0.12:
            parts.append(pick(rng, ["No single spot decided it; the signs are spread across the picture.",
                                    "The clues are scattered all over the picture rather than in one place."]))
        else:
            parts.append(pick(rng, ["A handful of areas shared the decision.",
                                    "The decision rests on a few areas rather than the whole picture."]))
        if center > 0.65:
            parts.append("Most of the evidence sits toward the middle of the picture.")
        elif center < 0.35:
            parts.append("Most of the evidence sits near the edges of the picture.")
    n_opp = int(((-sign * eff) >= MIN_EFFECT).sum())
    if n_opp:
        parts.append(f"{'One area pulled' if n_opp == 1 else f'{n_opp} areas pulled'} the other way, toward "
                     f"'{other}', but not strongly enough to change the outcome.")
    else:
        parts.append(pick(rng, [f"Nothing in the picture argued strongly for '{other}'.",
                                f"I found no strong sign pointing toward '{other}'."]))
    return " ".join(parts)


def test_sentences(z, z_flip, z_hidden, regions, cal, verdict, rng):
    out = []
    if z_hidden is not None and regions:
        n = len(regions)
        v_h = verdict_from_margin(z_hidden, cal)
        spots = "that spot" if n == 1 else f"those {n} spots"
        if v_h != verdict:
            out.append(f"As a test I covered {spots} and looked again: my answer changed to '{v_h}', "
                       f"so {'it really mattered' if n == 1 else 'they really mattered'}.")
        elif abs(z_hidden - neutral_z(cal)) < 0.5 * abs(z - neutral_z(cal)):
            out.append(f"As a test I covered {spots} and looked again: my answer became much weaker but "
                       f"did not flip.")
        else:
            out.append(pick(rng, [f"As a test I covered {spots}: my answer hardly changed, so the same kind "
                                  f"of clue shows up in other parts of the picture too.",
                                  f"Even with {spots} hidden I reached the same conclusion, which means the "
                                  f"clues are not limited to one place."]))
    v_f = verdict_from_margin(z_flip, cal)
    if v_f == verdict:
        out.append(pick(rng, ["A mirrored copy of the picture gave the same conclusion, which suggests the "
                              "answer is not a fluke.",
                              "I also checked a mirrored copy and reached the same conclusion."]))
    else:
        out.append(f"A mirrored copy of the picture gave a different answer ('{v_f}'), so please treat "
                   f"this result with extra care.")
    return " ".join(out)
HEADLINES = {
    "likely AI-generated": ["This picture is probably AI-generated.", "I believe this image was made by an AI.",
                            "My verdict: this looks AI-generated.", "This looks like the work of an image generator."],
    "likely real": ["This picture is probably a real photo.", "I believe this is a genuine camera photo.",
                    "My verdict: this looks like a real photograph.", "This looks like it came out of a real camera."],
    "uncertain": ["I can't tell for sure whether this picture is real or AI-generated.",
                  "This one is a toss-up for me: it could be real or AI-generated.",
                  "I'm torn on this picture and prefer not to guess."]}
TRACES = {"likely AI-generated": ["Here, the traces look more like those of AI-made images.",
                                  "In this picture, the fingerprints lean toward an image generator."],
          "likely real": ["Here, the traces look like the natural imperfections of a camera.",
                          "In this picture, the fingerprints lean toward a real camera."],
          "uncertain": ["Here, the traces I found point in both directions."]}
INTRO = ["I compare pictures with what I learned from thousands of real photos and AI-made images, "
         "looking for tiny traces the eye rarely notices.",
         "During training I saw thousands of camera photos and AI images, so I check whether this picture "
         "carries the faint traces I associate with each kind.",
         "Camera photos and AI images leave different tiny fingerprints. I look for those fingerprints "
         "rather than judging what the picture shows."]


def build_text(c):
    rng, z, p_ai, verdict, cal = c["rng"], c["z"], c["p_ai"], c["verdict"], c["cal"]
    lean = z - neutral_z(cal)  # > 0: the picture's own traces lean toward AI
    conflict = disagrees(p_ai, verdict)
    p_win = max(p_ai, 1 - p_ai)
    side = "AI-generated" if p_ai >= 0.5 else "real"
    tech_note, plain_note = trust_notes(cal)
    rule = "=" * 78
    L = [rule, f" {os.path.basename(c['path'])}", rule, f" MY ANSWER: {pick(rng, HEADLINES[verdict])}"]
    if conflict:
        traces = "AI-generated" if verdict == "likely AI-generated" else "real"
        L[-1] = " MY ANSWER: The picture's traces and the overall odds disagree."
        L.append(para(f"The traces point to '{traces}', but with how common you said AI pictures are, the "
                      f"overall chance favors '{side}' ({fmt_percent(p_win)}).", indent=" "))
    elif verdict == "uncertain":
        L.append(f" How sure am I? Not very. If I had to guess, I would lean slightly toward {side} "
                 f"({fmt_percent(p_win)}).")
    else:
        L.append(f" How sure am I? {'Very sure' if p_win >= SURE_P else 'Fairly sure'}: "
                 f"{fmt_percent(p_win)} chance it is {side}.")
    L += ["", f"   AI-generated  [{text_bar(p_ai)}] {fmt_percent(p_ai):>6s}",
          f"   Real photo    [{text_bar(1 - p_ai)}] {fmt_percent(1 - p_ai):>6s}"]
    ev = evidence_line(z, cal)
    if ev and cal.get("prior") is not None:
        ev += " (That count reflects the mix in my validation set, not your --prior setting.)"
    if ev:
        L += ["", para(ev)]
    if cal.get("prior") is not None:
        L.append(para(f"These percentages assume about {cal['prior']:.0%} of your pictures are AI-made."))
    L += ["", " WHY I THINK SO", para(pick(rng, INTRO)), para(pick(rng, TRACES[verdict])),
          "", para(context_sentence(c["img"], rng))]

    cells, tech_regions = cell_stats(c["g"]), []
    if c["regions"]:
        L += ["", para("These parts of the picture influenced me the most (numbered R1, R2, ... in the figure):")]
        ranks = ["my strongest clue", "the next strongest clue", "also an important clue"]
        for k, (r, cc, s) in enumerate(c["regions"], 1):
            plain, tech = region_phrases(r, cc, cells, rng)
            L += [f"     R{k}. {plain_place(r, cc)} - {ranks[min(k - 1, 2)]}", para(plain, indent="         ")]
            tech_regions.append(f"R{k} {ROWS[r]}-{COLS[cc]}: score change {s:.2f} | {tech}")
    L += ["", para(evidence_sentence(c["eff"], lean, rng)),
          para(test_sentences(z, c["z_flip"], c["z_hidden"], c["regions"], cal, verdict, rng))]
    if c["orig_size"][0] != c["orig_size"][1]:
        L += ["", para("Note: the picture is not square, so I only examined its central square part.")]

    L += ["", " PLEASE KEEP IN MIND", para("- This is my best estimate, not proof. I can be wrong."),
          para(f"- {plain_note}")]
    if not c["calibrated"]:
        L.append(para("- My calibration file was missing, so the percentages above are NOT calibrated "
                      "(run: python src/detect.py calibrate)."))
    L += [para("- Screenshots, strong compression, filters or edits can confuse me."),
          para("- My comments about smoothness or grain are hints about what I may have noticed, "
               "not proven reasons.")]

    if c["technical"]:
        hidden = f" | top-{len(c['regions'])} hidden z = {c['z_hidden']:+.3f}" if c["z_hidden"] is not None else ""
        L += ["", "-" * 78, " FOR TECHNICAL READERS",
              f"   P(AI) = {100 * p_ai:.3f}% | P(real) = {100 * (1 - p_ai):.3f}% (shown above as {fmt_percent(p_ai)} / "
              f"{fmt_percent(1 - p_ai)})",
              f"   raw score z = {z:+.3f} | mirrored z = {c['z_flip']:+.3f}{hidden}",
              f"   temperature T = {cal['T']:.3f}, bias b = {cal.get('b', 0.0):+.3f} ({'fit on val' if c['calibrated'] else 'DEFAULT, not calibrated'})",
              f"   decision thresholds: real if z <= {cal['z_lo']:.2f}, AI if z >= {cal['z_hi']:.2f}, else uncertain",
              f"   confidence label: {confidence(p_ai, verdict)}"]
        if cal.get("ece_val") is not None and cal.get("ece_test") is not None:
            L.append(f"   calibration error (ECE): val {cal['ece_val']:.3f} | unseen generators {cal['ece_test']:.3f}")
        if cal.get("prior") is not None:
            L.append(f"   prior shift: val prior {cal.get('val_prior', 0.5):.2f} -> assumed {cal['prior']:.2f} "
                     "(changes the percentage only, not the verdict)")
        L += [f"   {t}" for t in tech_regions] + [para(tech_note)]
    return "\n".join(L)


def quick_line(r, technical):
    if disagrees(r["p_ai"], r["verdict"]):
        s = f"not sure: traces say '{r['verdict']}', but P(AI) = {fmt_percent(r['p_ai'])} with your prior"
    elif r["verdict"] == "uncertain":
        s = f"not sure (P(AI) = {fmt_percent(r['p_ai'])})"
    else:
        ai = r["verdict"] == "likely AI-generated"
        s = f"{'probably AI-generated' if ai else 'probably a real photo'} " \
            f"({fmt_percent(r['p_ai'] if ai else 1 - r['p_ai'])})"
    return s + (f" | P(AI)={fmt_percent(r['p_ai'])} z={r['margin']:+.2f}" if technical else "")

# ============================================================================
# Research-style result figure
# ============================================================================
def panel(ax, letter, title, ticks=False):
    ax.text(-0.02, 1.07, f"({letter})", transform=ax.transAxes, fontsize=12, fontweight="bold",
            va="bottom", ha="right")
    ax.set_title(title)
    if not ticks:
        ax.set_xticks([])
        ax.set_yticks([])


def cbar(fig, ax, im, label):
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03).set_label(label, fontsize=8)


def make_caption(name, k, calibrated):
    cal_txt = ("thresholds and P(AI) come from the calibration fitted on validation data" if calibrated
               else "thresholds are DEFAULT values and P(AI) is NOT calibrated because no calibration file was found")
    return (f"Figure 1 | Detector analysis of '{name}'. (a) Input after resizing the shorter side to {SIZE} px and "
            f"center-cropping, with the {GRID}x{GRID} occlusion grid. (b) Occlusion sensitivity: each cell was "
            f"replaced by its mean color and the change in decision score, delta-s = z - z(occluded), is shown; "
            f"red cells support 'AI-generated', blue cells support 'real'. Numbered boxes mark the {k} most "
            f"influential cells. (c) Local sharpness (variance of the Laplacian) per cell. (d) Absolute "
            f"high-pass residual (image minus Gaussian blur, sigma = 1 px). (e) Decision score z = "
            f"logit(AI) - logit(real) against the decision thresholds (shaded: real / uncertain / AI); {cal_txt}. "
            f"(f) Radially averaged power spectrum of the image. (g) The most influential cells, magnified. "
            f"(h) Robustness: score for the original image, a horizontally mirrored copy, and with the top-{k} "
            f"cells hidden together. Panels (c), (d) and (f) are descriptive statistics, correlated with but "
            f"not proven causes of the decision.")


def save_figure(c, tag="", pdf=False):
    os.makedirs(OUT, exist_ok=True)
    img, g, eff, regions, cal = c["img"], c["g"], c["eff"], c["regions"], c["cal"]
    z, z_flip, z_hidden, p_ai, verdict = c["z"], c["z_flip"], c["z_hidden"], c["p_ai"], c["verdict"]
    name = os.path.basename(c["path"])
    answers = {"likely AI-generated": "probably AI-generated", "likely real": "probably a real photo",
               "uncertain": "uncertain"}
    cells = cell_stats(g)

    with plt.rc_context({"font.family": "serif", "font.size": 9, "axes.titlesize": 10,
                         "axes.labelsize": 9, "axes.linewidth": 0.8}):
        fig = plt.figure(figsize=(15, 11))
        gs = fig.add_gridspec(3, 4, height_ratios=[1, 0.9, 0.85], hspace=0.5, wspace=0.38,
                              left=0.05, right=0.97, top=0.92, bottom=0.17)

        # (a) input with grid
        ax = fig.add_subplot(gs[0, 0])
        ax.imshow(img)
        for i in range(1, GRID):
            ax.axhline(i * CELL - 0.5, color="white", lw=0.4, alpha=0.5)
            ax.axvline(i * CELL - 0.5, color="white", lw=0.4, alpha=0.5)
        panel(ax, "a", f"Input ({SIZE}x{SIZE} crop)", ticks=True)
        ax.set_xticks([0, SIZE // 2, SIZE - 1])
        ax.set_yticks([0, SIZE // 2, SIZE - 1])

        # (b) occlusion sensitivity
        ax = fig.add_subplot(gs[0, 1])
        ax.imshow(img)
        lim = max(float(np.abs(eff).max()), 1e-6)
        hm = ax.imshow(np.kron(eff, np.ones((CELL, CELL))), cmap="coolwarm", vmin=-lim, vmax=lim, alpha=0.6)
        for k, (r, cc, _) in enumerate(regions, 1):
            ax.add_patch(Rectangle((cc * CELL - 0.5, r * CELL - 0.5), CELL, CELL, fill=False,
                                   edgecolor="black", lw=1.8))
            ax.text(cc * CELL + 3, r * CELL + 13, f"R{k}", fontsize=8, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="black", lw=0.6))
        cbar(fig, ax, hm, "delta-s  (red: AI, blue: real)")
        panel(ax, "b", "Occlusion sensitivity")

        # (c) local sharpness
        ax = fig.add_subplot(gs[0, 2])
        S = np.array([[np.log10(cells[(r, cc)][0] + 1) for cc in range(GRID)] for r in range(GRID)])
        cbar(fig, ax, ax.imshow(S, cmap="viridis", extent=[0, SIZE, SIZE, 0], interpolation="nearest"),
             "log10 local sharpness")
        panel(ax, "c", "Local sharpness per cell", ticks=True)

        # (d) high-frequency residual
        ax = fig.add_subplot(gs[0, 3])
        resid = np.abs(g - gaussian_filter(g, 1.0))
        cbar(fig, ax, ax.imshow(resid, cmap="magma", vmin=0, vmax=max(float(np.percentile(resid, 99)), 1e-6)),
             "|high-pass residual|")
        panel(ax, "d", "High-frequency residual")

        # (e) decision scale
        ax = fig.add_subplot(gs[1, 0:2])
        xl = max(6.0, abs(z) + 1.5, abs(z_flip) + 1.5, abs(cal["z_lo"]) + 1, abs(cal["z_hi"]) + 1)
        for x0, x1, col, al, lab in [(-xl, cal["z_lo"], BLUE, 0.25, "real"),
                                     (cal["z_lo"], cal["z_hi"], "gray", 0.2, "uncertain"),
                                     (cal["z_hi"], xl, RED, 0.25, "AI-generated")]:
            ax.axvspan(x0, x1, color=col, alpha=al)
            ax.text((x0 + x1) / 2, 0.93, lab, ha="center", va="top", fontsize=9, style="italic")
        ax.axvline(z, color="black", lw=2.2, label=f"original  z = {z:+.2f}")
        ax.plot([z_flip], [0.35], "v", color="black", ms=8, label=f"mirrored  z = {z_flip:+.2f}")
        if z_hidden is not None:
            ax.plot([z_hidden], [0.2], "s", color="dimgray", ms=7,
                    label=f"top-{len(regions)} hidden  z = {z_hidden:+.2f}")
        ax.text(z, 0.62, f" P(AI) = {fmt_percent(p_ai)} ", ha="left" if z < xl * 0.55 else "right",
                fontsize=10, fontweight="bold", bbox=dict(boxstyle="round", fc="white", ec="black", lw=0.8))
        ax.set_xlim(-xl, xl)
        ax.set_ylim(0, 1)
        ax.set_xlabel("decision score  z = logit(AI) - logit(real)")
        ax.legend(loc="lower center", fontsize=8, ncol=3, frameon=True, bbox_to_anchor=(0.5, -0.02))
        panel(ax, "e", "Decision score and thresholds", ticks=True)
        ax.set_yticks([])

        # (f) power spectrum
        ax = fig.add_subplot(gs[1, 2:4])
        freqs, lp = radial_psd(g)
        ax.plot(freqs, lp, color="black", lw=1.8)
        ax.set_xscale("log")
        ax.set_xlabel("spatial frequency (cycles / pixel)")
        ax.set_ylabel("log10 power")
        ax.grid(alpha=0.3, lw=0.5)
        panel(ax, "f", "Radially averaged power spectrum", ticks=True)

        # (g) magnified key cells
        sub = gs[2, 0:3].subgridspec(1, 3, wspace=0.12)
        for k in range(3):
            ax = fig.add_subplot(sub[0, k])
            if k >= len(regions):
                ax.axis("off")
                continue
            r, cc, s = regions[k]
            ax.imshow(img.crop((cc * CELL, r * CELL, (cc + 1) * CELL, (r + 1) * CELL)).resize((160, 160), Image.NEAREST))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"R{k + 1}: {ROWS[r]}-{COLS[cc]}\ndelta-s = {s:.2f}", fontsize=8)
            if k == 0:
                ax.text(-0.02, 1.2, "(g)", transform=ax.transAxes, fontsize=12, fontweight="bold", ha="right")

        # (h) robustness
        ax = fig.add_subplot(gs[2, 3])
        labels, vals = ["original", "mirrored"], [z, z_flip]
        if z_hidden is not None:
            labels.append(f"top-{len(regions)} hidden")
            vals.append(z_hidden)
        ax.barh(labels[::-1], vals[::-1], color=[RED if v >= neutral_z(cal) else BLUE for v in vals[::-1]])
        for x in (0, cal["z_lo"], cal["z_hi"]):
            ax.axvline(x, color="black" if x == 0 else "gray", ls="-" if x == 0 else "--", lw=0.8)
        ax.set_xlabel("score z")
        panel(ax, "h", "Robustness checks", ticks=True)

        fig.suptitle(f"{name}: {answers[verdict]}  (P(AI) = {fmt_percent(p_ai)})",
                     fontsize=14, fontweight="bold", y=0.975)
        fig.text(0.05, 0.015, textwrap.fill(make_caption(name, max(1, len(regions)), c["calibrated"]), width=185),
                 fontsize=8.5, va="bottom", ha="left")

        base = f"{OUT}/{tag}{os.path.splitext(name)[0]}_result"
        fig.savefig(base + ".png", dpi=FIG_DPI)
        if pdf:
            fig.savefig(base + ".pdf")
        plt.close(fig)
    return base + ".png"

# ============================================================================
# Public analysis functions
# ============================================================================
def _summary(path, z, p_ai, verdict, calibrated=None):
    d = {"path": path, "p_ai": p_ai, "p_ai_percent": round(100 * p_ai, 3),
         "p_real_percent": round(100 * (1 - p_ai), 3), "margin": z, "verdict": verdict,
         "confidence": confidence(p_ai, verdict)}
    if calibrated is not None:
        d["calibrated"] = calibrated
    return d


def analyze(model, cal, path, top_k=TOP_K, figure=True, technical=False, tag="", calibrated=True, pdf=False):
    """Full analysis of one image: verdict, percentage, explanation text, figure and report file."""
    orig_size = Image.open(path).size
    img = load_image(path)
    z, eff, z_flip = occlusion_effects(model, img)
    p_ai, verdict = calibrated_p_ai(z, cal), verdict_from_margin(z, cal)
    regions = find_regions(eff, z - neutral_z(cal), top_k)
    z_hidden = float(margins(model, [cover(img, regions)])[0]) if regions else None
    seed = int(hashlib.sha256(img.tobytes()).hexdigest()[:12], 16)   # same image -> same wording
    ctx = {"path": path, "img": img, "g": gray(img), "eff": eff, "z": z, "z_flip": z_flip, "z_hidden": z_hidden,
           "p_ai": p_ai, "verdict": verdict, "cal": cal, "calibrated": calibrated, "regions": regions,
           "orig_size": orig_size, "technical": technical, "rng": random.Random(seed)}
    text = build_text(ctx)
    fig_path = report = None
    if figure:
        fig_path = save_figure(ctx, tag, pdf)
        report = fig_path.replace("_result.png", "_report.txt")
        with open(report, "w") as fh:
            fh.write(text + "\n")
    return {**_summary(path, z, p_ai, verdict, calibrated), "margin_mirrored": z_flip,
            "margin_regions_hidden": z_hidden, "text": text, "figure": fig_path, "report": report}


def quick_check(model, cal, path):
    """Verdict and percentage only (one model call, no explanation)."""
    z = float(margins(model, [load_image(path)])[0])
    return _summary(path, z, calibrated_p_ai(z, cal), verdict_from_margin(z, cal))

# ============================================================================
# Command line
# ============================================================================
def collect(paths):
    files = []
    for p in paths:
        if os.path.isdir(p):
            for root, _, names in os.walk(p):
                files += [os.path.join(root, n) for n in sorted(names) if os.path.splitext(n)[1].lower() in EXTS]
        elif os.path.isfile(p):
            files.append(p)
        else:
            print("not found:", p, file=sys.stderr)
    return files


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "calibrate":
        from calibration import calibrate_main
        return calibrate_main(sys.argv[2:])

    ap = argparse.ArgumentParser(description="Detect AI-generated images and explain the decision. "
                                             "(Use 'detect.py calibrate --run NAME' to calibrate a model.)")
    ap.add_argument("inputs", nargs="*", help="image files and/or folders")
    ap.add_argument("--run", default=None, help="trained run name or checkpoint directory")
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                    help="inference device (default: CUDA when available, otherwise CPU)")
    ap.add_argument("--fast", action="store_true", help="one-line answers only (no explanation, no figure)")
    ap.add_argument("--no_figure", action="store_true", help="skip saving the figure")
    ap.add_argument("--pdf", action="store_true", help="also save the figure as a vector PDF")
    ap.add_argument("--show", action="store_true", help="open each figure in your image viewer")
    ap.add_argument("--technical", action="store_true", help="add exact numbers for technical readers")
    ap.add_argument("--prior", type=float, default=None,
                    help="expected fraction of AI pictures among yours (0-1); adjusts the percentage only")
    ap.add_argument("--top_k", type=int, default=TOP_K, help="how many important regions to describe")
    ap.add_argument("--limit", type=int, default=0, help="process at most N images")
    ap.add_argument("--csv", default="", help="save results as CSV")
    ap.add_argument("--json", default="", help="save results as JSON")
    a = ap.parse_args()
    if not a.inputs:
        ap.error("give at least one image or folder")
    if a.prior is not None and not 0 < a.prior < 1:
        ap.error("--prior must be strictly between 0 and 1")

    files = collect(a.inputs)[:a.limit or None]
    if not files:
        sys.exit("no images found")

    a.run = resolve_run(RUN if a.run is None else a.run, strict=a.run is not None)
    print(f"Model folder: {run_dir(a.run)}")
    model = load_model(a.run, device=a.device)
    cal, has_cal = get_calibration(a.run)
    cal["prior"] = a.prior
    if not has_cal:
        print(f"Note: there is no calibration.json in {run_dir(a.run)}.\n"
              f"      Run 'python src/detect.py calibrate --run {a.run or '<name>'}' first; until then the\n"
              f"      thresholds are defaults and the percentages are NOT calibrated.\n")
    if a.technical:
        print(f"Model: {'Swin + frequency branch' if model.meta['use_freq'] else 'Swin only'} on {model_device(model)}\n")
    if not a.fast:
        print(LEGEND)

    rows, many = [], len(files) > 1
    for i, path in enumerate(files, 1):
        try:
            if a.fast:
                r = quick_check(model, cal, path)
                print(f"[{i}/{len(files)}] {os.path.basename(path)}: {quick_line(r, a.technical)}")
            else:
                r = analyze(model, cal, path, a.top_k, figure=not a.no_figure, technical=a.technical,
                            tag=f"{i:03d}_" if many else "", calibrated=has_cal, pdf=a.pdf)
                print(f"\n[{i}/{len(files)}]\n{r['text']}")
                if r["figure"]:
                    print(f"\n Figure saved: {r['figure']}\n Report saved: {r['report']}\n")
                    if a.show:
                        Image.open(r["figure"]).show()
        except Exception as e:  # noqa: BLE001  keep going on unreadable files
            print(f"[{i}/{len(files)}] ERROR {path}: {e}", file=sys.stderr)
            continue
        rows.append(r)

    if rows and many:
        print("Summary:", pd.Series([r["verdict"] for r in rows]).value_counts().to_dict())
    if a.fast:
        print("\n" + trust_notes(cal)[1])

    if a.csv and rows:
        os.makedirs(os.path.dirname(os.path.abspath(a.csv)), exist_ok=True)
        table = [{**{k: v for k, v in r.items() if k != "text"},
                  **({"explanation": r["text"].replace("\n", " | ")} if "text" in r else {})} for r in rows]
        pd.DataFrame(table).to_csv(a.csv, index=False)
        print("Saved:", a.csv)
    if a.json and rows:
        os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
        with open(a.json, "w") as fh:
            json.dump(rows, fh, indent=2)
        print("Saved:", a.json)



if __name__ == "__main__":
    main()
