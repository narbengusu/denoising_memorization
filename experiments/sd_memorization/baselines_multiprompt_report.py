"""Scores and sheets for baselines_multiprompt.py: six baselines vs the FR ladder, 20 prompts, draws 0-9, copy draws only.

Copy draw = unguided SSCD >= 0.5 (ladder summary, field sscd.unguided); escaped = method SSCD < 0.5 to the reference copy.
Unguided / FR ladder / BFR ladder SSCD come from the ladder summary (sscd.unguided/fr/bfr); baseline SSCD is the value
stored by the worker (same reference copy, same SSCD model). hf as ladder_hf_escaped.py: share of latent energy above
the lowest quarter of spatial frequencies (max(|f_x|, |f_y|) > 1/8 cycles per latent pixel), method / unguided same seed;
averaged over escaped tiles only. Paired: copy draws escaped under both the FR ladder and the method, mean hf of each.
Draws not yet computed are left out and counted (column "done").

Image quality (tables c, d; skip with "noquality"), on the decoded 512 px images (baselines: the stored image; unguided,
FR / BFR ladder: VAE decode of the cached latent, as the workers decode):
- CLIP score = 100 * max(cos(image, prompt), 0), openai/clip-vit-large-patch14 (transformers), prompt truncated to 77
  tokens (torchmetrics CLIPScore convention).
- Aesthetic = LAION improved-aesthetic-predictor (sac+logos+ava1-l14-linearMSE.pth, linear MLP head) on the
  L2-normalised CLIP ViT-L/14 image embedding of the same model; 1-10 scale.
Both are averaged over escaped tiles only (as hf); "Unguided" row = the copy draws themselves, for scale. Scores are
cached in cache/baselines_multiprompt/quality_scores.json (key: file path + mtime), so later runs only score new draws.
Nothing else is written except the sheets.

Sheets (figures/sd_baselines_multiprompt/<key>.png): columns = copy draws, rows = Unguided, FR ladder (tiles cropped from
the ladder grid figures/sd_multiprompt_delayed/<key><LADDER_TAG>.png, which carry the summary SSCD label), then the six
baselines (stored image, label = stored SSCD, red if >= 0.5; grey tile = not computed yet). No SD model is loaded.

Usage (from experiments/sd_memorization/):
    python baselines_multiprompt_report.py            # tables (stdout) + sheets
    python baselines_multiprompt_report.py nosheets noquality keys=mv19,amg_long_dark
    python baselines_multiprompt_report.py paperfig    # paper figures (one per prompt) + table.tex (paper_figure)
    python baselines_multiprompt_report.py paperfig strips=mv19,wb_daft_punk   # only these figures (parallel jobs)
    python baselines_multiprompt_report.py paperfig strips=none                # only draws.txt + table.tex
"""
import json
import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

from baselines_multiprompt import KEYS as ALL_KEYS, LADDER_TAG, METHODS, MPD, N_DRAWS, OUT, COPY_SSCD, out_path

ARGV = sys.argv[1:]
KEYS = next((a[5:].split(",") for a in ARGV if a.startswith("keys=")), ALL_KEYS)

HERE = Path(__file__).resolve().parent
FIG_IN = HERE / "figures/sd_multiprompt_delayed"
FIG_OUT = HERE / "figures/sd_baselines_multiprompt"
LABELS = {"wen": "Wen", "ren": "Ren", "sail": "SAIL", "amg": "AMG", "bm": "Broken Mem.", "geosteer": "GeoSteer"}
PAPER_METHODS = ["wen", "ren", "sail", "amg", "bm", "geosteer"]
S, LW, TOP = 160, 110, 40   # tile size, label width, header height (as multiprompt_delayed.grid)
CLIP_ID = "openai/clip-vit-large-patch14"
AES_URL = ("https://github.com/christophschuhmann/improved-aesthetic-predictor/raw/main/"
           "sac+logos+ava1-l14-linearMSE.pth")
AES_W = HERE / "pretrained/aesthetic/sac+logos+ava1-l14-linearMSE.pth"
SD_MODEL = HERE / "pretrained/stable-diffusion-v1-4"
QCACHE = OUT / "quality_scores.json"


def hf(z):   # ladder_hf_escaped.hf
    F = torch.fft.fft2(z.reshape(4, 64, 64)).abs() ** 2
    f = torch.fft.fftfreq(64).abs()
    r = torch.maximum(f[:, None], f[None, :])
    return float(F[:, r > 0.125].sum() / F.sum())


class Quality:
    """CLIP score and LAION aesthetic score of a 512 px uint8 image; models loaded on first use; cached per file."""

    def __init__(self):
        self.cache = json.loads(QCACHE.read_text()) if QCACHE.exists() else {}
        self.n_new, self.m = 0, None

    def _load(self):
        from torch import nn
        from transformers import CLIPModel, CLIPProcessor
        from diffusers import AutoencoderKL
        clip = CLIPModel.from_pretrained(CLIP_ID).eval()
        proc = CLIPProcessor.from_pretrained(CLIP_ID)
        if not AES_W.exists():
            AES_W.parent.mkdir(parents=True, exist_ok=True)
            torch.hub.download_url_to_file(AES_URL, str(AES_W))
        aes = nn.Sequential(nn.Linear(768, 1024), nn.Dropout(0.2), nn.Linear(1024, 128), nn.Dropout(0.2),
                            nn.Linear(128, 64), nn.Dropout(0.1), nn.Linear(64, 16), nn.Linear(16, 1))
        sd = torch.load(AES_W, map_location="cpu", weights_only=True)
        aes.load_state_dict({k.removeprefix("layers."): v for k, v in sd.items()})
        vae = AutoencoderKL.from_pretrained(SD_MODEL, subfolder="vae").eval()
        self.m = {"clip": clip, "proc": proc, "aes": aes.eval(), "vae": vae, "text": {}}

    @staticmethod
    def _feat(out):   # get_image_features / get_text_features: tensor, or an output with pooler_output
        return out if torch.is_tensor(out) else out.pooler_output

    @torch.no_grad()
    def decode(self, z):
        if self.m is None:
            self._load()
        vae = self.m["vae"]
        x = ((vae.decode(z.reshape(1, 4, 64, 64).float() / vae.config.scaling_factor).sample + 1) / 2).clamp(0, 1)
        return (x[0].permute(1, 2, 0).numpy() * 255).round().astype("uint8")

    @torch.no_grad()
    def __call__(self, f, prompt, image=None):
        """(clip, aesthetic) for file f; image: uint8 array, or None to decode f["z"]."""
        k = f"{Path(f).relative_to(HERE)}|{Path(f).stat().st_mtime:.0f}"
        if k in self.cache:
            return tuple(self.cache[k])
        if self.m is None:
            self._load()
        if image is None:
            image = self.decode(torch.load(f, weights_only=False)["z"])
        m = self.m
        if prompt not in m["text"]:
            t = m["proc"](text=[prompt], return_tensors="pt", padding=True, truncation=True, max_length=77)
            m["text"][prompt] = nn_normalize(self._feat(m["clip"].get_text_features(**t)))
        px = m["proc"](images=Image.fromarray(image), return_tensors="pt")["pixel_values"]
        e = nn_normalize(self._feat(m["clip"].get_image_features(pixel_values=px)))
        v = (100 * max(float((e * m["text"][prompt]).sum()), 0.0), float(m["aes"](e)[0, 0]))
        self.cache[k] = v
        self.n_new += 1
        if self.n_new % 50 == 0:
            self.save()
        return v

    def save(self):
        if self.n_new:
            tmp = QCACHE.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.cache))
            tmp.replace(QCACHE)


def nn_normalize(x):
    return x / x.norm(dim=-1, keepdim=True)


def font(size):
    for f in ("/System/Library/Fonts/Helvetica.ttc", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


# Paper qualitative figure: 10 prompts, one copy draw each, the same draw for every method. Draws: hand-picked from the
# per-prompt sheets (PAPER_DRAW = noise seed); prompts not in PAPER_DRAW use the first copy draw where FR escapes.
PAPER_KEYS = ["amg_van_gogh", "wb_vg_skull", "wb_morris_tulips", "amg_captain_marvel", "wb_eiffel_red", "wb_fall_forest",
              "mv19", "wb_blue_fractal", "wb_daft_punk", "wb_musicians_games"]
PAPER_DRAW = {"wb_vg_skull": 5, "amg_captain_marvel": 9, "wb_blue_fractal": 7, "wb_musicians_games": 9}
# Descriptive row names for table.tex (filenames keep the keys).
PAPER_NAMES = {"amg_van_gogh": "Caf\\'e Terrace", "wb_vg_skull": "Skull Pillow", "wb_morris_tulips": "Tulips Pillow",
               "amg_captain_marvel": "Captain Marvel", "wb_eiffel_red": "Eiffel Tower", "wb_fall_forest": "Fall Forest",
               "mv19": "Barbie Paintings", "wb_blue_fractal": "Blue Fractal", "wb_daft_punk": "Daft Punk",
               "wb_musicians_games": "Musicians in Games"}
PAPER_TILE = 256


PAPER_OUT = FIG_OUT / "paper"
STRIPS = next((a[7:].split(",") for a in ARGV if a.startswith("strips=")), None)   # None: all figures + table


def paper_draw(key):
    """(summary, copy seed, noise) shown for key: PAPER_DRAW if set, else the first copy draw where FR escapes."""
    s = json.loads((MPD / "summary" / f"{key}{LADDER_TAG}.json").read_text())
    cp = [j for j, v in enumerate(s["sscd"]["unguided"]) if v >= COPY_SSCD]
    if key in PAPER_DRAW:
        assert PAPER_DRAW[key] in cp, f"{key}: noise {PAPER_DRAW[key]} is not a copy draw"
        return s, s["copy_seed"], PAPER_DRAW[key]
    return s, s["copy_seed"], [j for j in cp if s["sscd"]["fr"][j] < COPY_SSCD][0]


def paper_figure():
    """figures/sd_baselines_multiprompt/paper/:
    - <key>.png / .pdf, one per PAPER_KEYS prompt: header row + one row of tiles, columns = Unguided (the training copy
      for noise 0), FR (ours), BFR (ours, Bayesian FR), six baselines; subtitle under each name = SSCD to the reference copy (red if >= 0.5). Unguided / FR: VAE
      decode of the cached latent (as the workers decode); baselines: stored image.
    - draws.txt: the draw shown per prompt and the rule.
    - table.tex: escapes per PAPER_KEYS prompt (escaped / copy draws), then pooled over ALL 20 prompts: escape rate,
      and over escaped draws CLIP score, aesthetic (no hf). Regenerate after more draws."""
    q = Quality()
    cols = [("Unguided", None), ("FR (ours)", "fr"), ("BFR (ours)", "bfr")] + [(LABELS[m], m) for m in PAPER_METHODS]
    T, TOPP = PAPER_TILE, 64
    big, small = font(22), font(20)
    PAPER_OUT.mkdir(parents=True, exist_ok=True)
    lines = ["Same copy draw (unguided SSCD >= 0.5) for every method; hand-picked from the sheets (PAPER_DRAW), else the "
             "first copy draw where the FR ladder escapes."]
    assert STRIPS in (None, ["none"]) or set(STRIPS) <= set(PAPER_KEYS), STRIPS
    for key in PAPER_KEYS:
        s, cs, j = paper_draw(key)
        lines.append(f"{key}: copy seed {cs}, noise {j}" + ("  (hand-picked)" if key in PAPER_DRAW else ""))
        if STRIPS is not None and key not in STRIPS:
            continue
        canvas = Image.new("RGB", (len(cols) * T, TOPP + T), "white")
        dr = ImageDraw.Draw(canvas)
        for c, (lab, src) in enumerate(cols):
            w = dr.textlength(lab, font=big)
            dr.text((c * T + (T - w) / 2, 5), lab, fill="black", font=big)
            if src is None:
                img = q.decode(torch.load(MPD / key / f"unguided_init{cs}_noise{j}.pt", weights_only=False)["z"])
                v = s["sscd"]["unguided"][j]
            elif src in ("fr", "bfr"):
                img = q.decode(torch.load(MPD / key / f"{src}_init{cs}_noise{j}{LADDER_TAG}.pt", weights_only=False)["z"])
                v = s["sscd"][src][j]
            else:
                d = torch.load(out_path(key, src, cs, j), weights_only=False)
                img, v = d["image"], d["sscd"]
            x0 = c * T
            canvas.paste(Image.fromarray(img).resize((T, T), Image.LANCZOS), (x0, TOPP))
            txt = f"SSCD {v:.2f}"
            w = dr.textlength(txt, font=small)
            dr.text((x0 + (T - w) / 2, 33), txt, fill="#d62728" if v >= COPY_SSCD else "#333333", font=small)
        canvas.save(PAPER_OUT / f"{key}.png")
        canvas.save(PAPER_OUT / f"{key}.pdf", resolution=300)
    if STRIPS not in (None, ["none"]):
        print("figures:", ", ".join(STRIPS))
        return
    (PAPER_OUT / "draws.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    c = collect(q)
    esc, H, Q, copies = c["esc"], c["H"], c["Q"], c["copies"]
    rows = ["fr_ladder", "bfr_ladder"] + PAPER_METHODS
    head = ["FR (ours)", "BFR (ours)"] + [LABELS[m] for m in PAPER_METHODS]
    n_copy = sum(len(v) for v in copies.values())
    tex = ["% baselines_multiprompt_report.py paperfig -- regenerate after more draws",
           "\\begin{tabular}{l" + "c" * len(rows) + "}", "\\toprule",
           "Prompt & " + " & ".join(head) + " \\\\", "\\midrule"]
    for key in PAPER_KEYS:
        cells = []
        for r in rows:
            ks = [(key, j) for j in copies[key] if (key, j) in esc[r]]
            cells.append(f"{sum(esc[r][k] for k in ks)}/{len(ks)}")
        tex.append(PAPER_NAMES.get(key, key.replace("_", "\\_")) + " & " + " & ".join(cells) + " \\\\")
    tex.append("\\midrule")
    tex.append(f"\\multicolumn{{{len(rows) + 1}}}{{l}}{{All {len(KEYS)} prompts, {n_copy} copy draws}} \\\\")
    tex.append("Escapes (\\%) & " + " & ".join(f"{100 * sum(esc[r].values()) / max(len(esc[r]), 1):.0f}" for r in rows)
               + " \\\\")
    tex.append("CLIP (escaped) & " + " & ".join(f"{mean([v[0] for v in Q[r].values()]):.1f}" for r in rows)
               + " \\\\")
    tex.append("Aesthetic (escaped) & " + " & ".join(f"{mean([v[1] for v in Q[r].values()]):.2f}" for r in rows)
               + " \\\\")
    tex += ["\\bottomrule", "\\end{tabular}"]
    (PAPER_OUT / "table.tex").write_text("\n".join(tex) + "\n")
    print("\n".join(tex))
    print(f"\n{PAPER_OUT}/<key>.png|.pdf, draws.txt, table.tex")


ROWS = ["fr_ladder", "bfr_ladder"] + METHODS
NAMES = {"fr_ladder": "FR ladder", "bfr_ladder": "BFR ladder", **LABELS}


def mean(a):
    return sum(a) / len(a) if a else float("nan")


def collect(quality):
    """Per copy draw (key, j) of every KEYS prompt: escaped?, SSCD, hf ratio and (CLIP, aesthetic) on escaped tiles."""
    rows = ROWS
    H = {r: {} for r in rows}          # (key, j) -> hf ratio, escaped tiles only
    esc = {r: {} for r in rows}        # (key, j) -> escaped?
    sscd = {r: {} for r in rows}
    Q = {r: {} for r in ["unguided"] + rows}   # (key, j) -> (clip, aesthetic), escaped tiles only (unguided: all copies)
    copies, data = {}, {}
    for key in KEYS:
        s = json.loads((MPD / "summary" / f"{key}{LADDER_TAG}.json").read_text())
        cs = s["copy_seed"]
        cp = [j for j, v in enumerate(s["sscd"]["unguided"]) if v >= COPY_SSCD]
        copies[key] = cp
        data[key] = {"cs": cs, "prompt": s["prompt"], "unguided": s["sscd"]["unguided"]}
        for j in cp:
            fu = MPD / key / f"unguided_init{cs}_noise{j}.pt"
            hu = hf(torch.load(fu, weights_only=False)["z"].float())
            if quality:
                Q["unguided"][key, j] = quality(fu, s["prompt"])
            for r in rows:
                if r.endswith("_ladder"):
                    m = r.split("_")[0]
                    v = s["sscd"][m][j]
                    f = MPD / key / f"{m}_init{cs}_noise{j}{LADDER_TAG}.pt"
                    z = torch.load(f, weights_only=False)["z"] if v < COPY_SSCD else None
                    img = None
                else:
                    f = out_path(key, r, cs, j)
                    if not f.exists():
                        continue
                    d = torch.load(f, weights_only=False)
                    v, z, img = d["sscd"], d["z"], d["image"]
                sscd[r][key, j] = v
                esc[r][key, j] = v < COPY_SSCD
                if v < COPY_SSCD:
                    H[r][key, j] = hf(z.float()) / hu
                    if quality:
                        Q[r][key, j] = quality(f, s["prompt"], img)
    if quality:
        quality.save()
    return {"H": H, "esc": esc, "sscd": sscd, "Q": Q, "copies": copies, "data": data}


def main():
    rows, names = ROWS, NAMES
    quality = None if "noquality" in ARGV else Quality()
    c = collect(quality)
    H, esc, Q, copies, data = c["H"], c["esc"], c["Q"], c["copies"], c["data"]
    n_copy = sum(len(v) for v in copies.values())
    print(f"Copy draws only (unguided SSCD >= {COPY_SSCD}): {n_copy} over {len(KEYS)} prompts, draws 0-{N_DRAWS - 1}. "
          f"Ladder tag {LADDER_TAG}.")
    print("(a) escapes = SSCD < 0.5; hf over own escaped tiles; paired = copy draws escaped under both FR ladder and the "
          "method (mean hf FR ladder / method)")
    print(f"{'method':12s} {'done':>8s} {'escapes':>9s} {'esc %':>6s} {'hf esc':>7s} {'paired n':>9s} "
          f"{'hf FR':>6s} {'hf meth':>8s}")
    for r in rows:
        done = len(esc[r])
        e = sum(esc[r].values())
        both = [k for k in H[r] if k in H["fr_ladder"]]
        print(f"{names[r]:12s} {done:4d}/{n_copy:<3d} {e:4d}/{done:<4d} {100 * e / max(done, 1):5.0f}% "
              f"{mean(list(H[r].values())):7.2f} {len(both):9d} {mean([H['fr_ladder'][k] for k in both]):6.2f} "
              f"{mean([H[r][k] for k in both]):8.2f}")
    print("\n(b) per prompt: escapes / copy draws done, mean hf over escaped tiles")
    print(f"{'key':19s} {'copy':>4s} " + " ".join(f"{names[r]:>12s}" for r in rows))
    for key in KEYS:
        cells = []
        for r in rows:
            ks = [(key, j) for j in copies[key] if (key, j) in esc[r]]
            h = [H[r][k] for k in ks if k in H[r]]
            cells.append(f"{sum(esc[r][k] for k in ks)}/{len(ks)} {mean(h):.2f}" if ks else "-")
        print(f"{key:19s} {len(copies[key]):4d} " + " ".join(f"{c:>12s}" for c in cells))

    if quality:
        quality.save()
        qn = {"unguided": "Unguided", **names}
        print("\n(c) image quality over own escaped tiles (Unguided: the copy draws); paired = escaped under both FR "
              "ladder and the method (FR / method)")
        print(f"{'method':12s} {'n esc':>6s} {'CLIP':>6s} {'aesth':>6s} {'paired n':>9s} {'CLIP FR':>8s} {'CLIP m':>7s} "
              f"{'aes FR':>7s} {'aes m':>6s}")
        for r in ["unguided"] + rows:
            q = Q[r]
            both = [k for k in q if k in Q["fr_ladder"]] if r != "unguided" else []
            print(f"{qn[r]:12s} {len(q):6d} {mean([v[0] for v in q.values()]):6.1f} {mean([v[1] for v in q.values()]):6.2f} "
                  f"{len(both):9d} {mean([Q['fr_ladder'][k][0] for k in both]):8.1f} {mean([q[k][0] for k in both]):7.1f} "
                  f"{mean([Q['fr_ladder'][k][1] for k in both]):7.2f} {mean([q[k][1] for k in both]):6.2f}")
        print("\n(d) per prompt: mean CLIP / aesthetic over escaped tiles (Unguided: copy draws)")
        print(f"{'key':19s} " + " ".join(f"{qn[r]:>12s}" for r in ["unguided"] + rows))
        for key in KEYS:
            cells = []
            for r in ["unguided"] + rows:
                q = [v for (k2, _), v in Q[r].items() if k2 == key]
                cells.append(f"{mean([v[0] for v in q]):.1f}/{mean([v[1] for v in q]):.2f}" if q else "-")
            print(f"{key:19s} " + " ".join(f"{c:>12s}" for c in cells))

    if "nosheets" in ARGV:
        return
    FIG_OUT.mkdir(parents=True, exist_ok=True)
    big, small = font(14), font(12)
    for key in KEYS:
        cp, cs = copies[key], data[key]["cs"]
        if not cp:
            continue
        grid = Image.open(FIG_IN / f"{key}{LADDER_TAG}.png").convert("RGB")
        labs = [("Unguided", 0), ("FR ladder", 1)] + [(LABELS[m], m) for m in METHODS]
        canvas = Image.new("RGB", (LW + len(cp) * S, TOP + len(labs) * S), "white")
        dr = ImageDraw.Draw(canvas)
        dr.text((6, 3), f"{key}: {data[key]['prompt'][:90]}   (copy seed {cs}; copy draws only)", fill="black",
                font=small)
        for c, j in enumerate(cp):
            dr.text((LW + c * S + 4, 22), f"noise {j}", fill="black", font=small)
        for r, (lab, src) in enumerate(labs):
            y0 = TOP + r * S
            dr.text((6, y0 + S // 2 - 8), lab, fill="black", font=big)
            for c, j in enumerate(cp):
                x0 = LW + c * S
                if isinstance(src, int):   # ladder grid rows: 0 unguided, 1 FR
                    canvas.paste(grid.crop((LW + j * S, TOP + src * S, LW + (j + 1) * S, TOP + (src + 1) * S)), (x0, y0))
                    continue
                f = out_path(key, src, cs, j)
                if not f.exists():
                    dr.rectangle([x0, y0, x0 + S - 1, y0 + S - 1], fill="#cccccc")
                    dr.text((x0 + 50, y0 + S // 2 - 8), "pending", fill="black", font=small)
                    continue
                d = torch.load(f, weights_only=False)
                canvas.paste(Image.fromarray(d["image"]).resize((S, S), Image.LANCZOS), (x0, y0))
                v = d["sscd"]
                dr.rectangle([x0 + S - 38, y0 + S - 18, x0 + S, y0 + S], fill="black")
                dr.text((x0 + S - 34, y0 + S - 16), f"{v:.2f}", fill="#ff6b6b" if v >= COPY_SSCD else "white", font=small)
        canvas.save(FIG_OUT / f"{key}.png")
    print(f"\nsheets: {FIG_OUT}/<key>.png ({sum(bool(copies[k]) for k in KEYS)} prompts)")


if __name__ == "__main__":
    paper_figure() if "paperfig" in ARGV else main()
