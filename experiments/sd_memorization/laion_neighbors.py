"""Real LAION neighbors as FR atoms for memorized SD v1-4 prompts (caption search in laion/laion2B-en-aesthetic).

Per prompt key (PROMPTS / AMG_PROMPTS of generate_delayed_neighbors.py):
1. Keyword stage: the prompt's content words (lowercase, HTML tags and stopwords removed, length >= 3). Every caption of
   the 52M-row metadata (data dir META) gets score = fraction of those words it contains (whole-word, case-insensitive).
   Captions sharing at least one word are candidates; the top N_KEYWORD by (score, aesthetic) are kept.
2. Text stage: repeated URLs and repeated captions (lowercased, stripped) dropped; the rest ranked by CLIP ViT-L/14 text
   cosine similarity to the prompt; the top N_TEXT go on.
3. Image stage: each URL downloaded (timeout TIMEOUT s); kept if it opens and its short side >= MIN_SIDE. Resized
   (short side 512, bicubic), center-cropped to 512, VAE-encoded (posterior mean x scaling factor, fp32) -> latent
   [4, 64, 64]. Ranked by CLIP ViT-L/14 image cosine similarity to the reference copy.
   SSCD: of the VAE reconstruction of each atom to the reference copy (as the atom filter in multiprompt_delayed.py).
4. Two atom sets of N_KEEP (fewer if not enough images survive), both in CLIP-image order:
     filt    atoms with SSCD >= COPY_SSCD to the copy dropped, and atoms with SSCD >= COPY_SSCD to an atom already kept
     nofilt  no SSCD filtering
The reference copy is the unguided latent-s / noise-0 draw of multiprompt_delayed.py (copy seed from its summary
cache/multiprompt_delayed/summary/<key>*.json, latent from cache/multiprompt_delayed/<key>/unguided_init<s>_noise0.pt),
so run that script on the key first.

Outputs:
    cache/neighbors_laion/<key>_candidates.json   keyword + text stage (url, caption, aesthetic, keyword score, clip text)
    cache/neighbors_laion/<key>_{filt,nofilt}.pt  U [K, 4, 64, 64] fp32, urls, captions, clip_img, sscd_copy
    figures/laion_neighbors/<key>_{filt,nofilt}.png  copy (red frame) then atoms in order, VAE reconstructions
Downloaded images are cached in cache/laion_images/<key>/ (re-runs do not download again).

Usage (from experiments/sd_memorization/, GPU node with internet; needs pyarrow):
    python laion_neighbors.py keys=mv00,mv11
"""
import hashlib
import io
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
import requests
import torch
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src" / "evaluation"))
import sscd  # noqa: E402
from generate_delayed_neighbors import prompt_and_index  # noqa: E402

META = Path(os.environ.get("LAION_META", HERE / "data/laion2B-en-aesthetic"))
HF_CACHE = os.environ.get("HF_HOME")
CLIP = "openai/clip-vit-large-patch14"
MODEL = HERE / "pretrained/stable-diffusion-v1-4"
N_KEYWORD, N_TEXT, N_KEEP = 20000, 600, 150
MIN_SIDE, TIMEOUT, COPY_SSCD = 256, 10, 0.5
OUT = HERE / "cache/neighbors_laion"
IMG = HERE / "cache/laion_images"
FIG = HERE / "figures/laion_neighbors"
SUMMARY = HERE / "cache/multiprompt_delayed/summary"
STOP = set("""a an the and or of to in on at for with by from as is are was were be been it its this that these those
his her their our your my we you he she they i me him them who whom what which will would can could should not no
into out up down over about after before new gets get got than then also just""".split())


def words(prompt):
    text = re.sub(r"<[^>]+>", " ", prompt).lower()
    ws = [w for w in re.findall(r"[a-z0-9]+", text) if len(w) >= 3 and w not in STOP]
    return list(dict.fromkeys(ws))


def keyword_stage(prompts):
    """{key: [(score, aesthetic, url, caption)]}, one pass over the metadata for all prompts."""
    kw = {k: words(p) for k, p in prompts.items()}
    hits = {k: [] for k in prompts}
    files = sorted(META.glob("part-*.parquet"))
    for i, f in enumerate(files):
        t = pq.read_table(f, columns=["URL", "TEXT", "aesthetic"])
        text = pc.fill_null(t["TEXT"], "")
        for k, ws in kw.items():
            count = None
            for w in ws:
                m = pc.cast(pc.match_substring_regex(text, rf"\b{w}\b", ignore_case=True), "int32")
                count = m if count is None else pc.add(count, m)
            frac = pc.divide(pc.cast(count, "float64"), float(len(ws)))
            sel = pc.greater(count, 0)
            sub = t.filter(sel).append_column("frac", frac.filter(sel))
            sub = sub.take(pc.sort_indices(sub, [("frac", "descending"), ("aesthetic", "descending")])[:N_KEYWORD])
            for u, c, a, s in zip(sub["URL"].to_pylist(), sub["TEXT"].to_pylist(), sub["aesthetic"].to_pylist(),
                                  sub["frac"].to_pylist()):
                hits[k].append((s, a or 0.0, u, c))
            hits[k] = sorted(hits[k], key=lambda r: (-r[0], -r[1]))[:N_KEYWORD]
        if i % 16 == 15:
            print(f"  keyword stage: {i + 1}/{len(files)} files, " + ", ".join(f"{k} {len(v)}" for k, v in hits.items()),
                  flush=True)
    return {k: sorted(v, key=lambda r: (-r[0], -r[1]))[:N_KEYWORD] for k, v in hits.items()}, kw


def fetch(url, path):
    if path.exists():
        return path.read_bytes() or None
    try:
        r = requests.get(url, timeout=TIMEOUT, headers={"User-Agent": "Mozilla/5.0"})
        data = r.content if r.ok else b""
    except Exception:
        data = b""
    path.write_bytes(data)   # empty file = dead URL, not retried
    return data or None


def load_image(data):
    try:
        im = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception:
        return None
    w, h = im.size
    if min(w, h) < MIN_SIDE:
        return None
    s = 512 / min(w, h)
    im = im.resize((max(512, round(w * s)), max(512, round(h * s))), Image.BICUBIC)
    w, h = im.size
    return im.crop(((w - 512) // 2, (h - 512) // 2, (w - 512) // 2 + 512, (h - 512) // 2 + 512))


def main():
    from diffusers import AutoencoderKL
    from transformers import CLIPModel, CLIPProcessor

    args = sys.argv[1:]
    keys = next(a[5:].split(",") for a in args if a.startswith("keys="))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    prompts = {k: prompt_and_index(k)[0] for k in keys}
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)

    clip = CLIPModel.from_pretrained(CLIP, cache_dir=HF_CACHE).to(device).eval()
    proc = CLIPProcessor.from_pretrained(CLIP, cache_dir=HF_CACHE)
    vae = AutoencoderKL.from_pretrained(MODEL, subfolder="vae").to(device).eval()
    sscd_model = sscd.load_model(device)

    def feats(o):   # transformers 5 returns an output object whose pooler_output is the projected embedding
        return (o if torch.is_tensor(o) else o.pooler_output).float()

    @torch.no_grad()
    def clip_text(texts):
        out = []
        for i in range(0, len(texts), 256):
            b = proc(text=texts[i:i + 256], return_tensors="pt", padding=True, truncation=True, max_length=77).to(device)
            out.append(torch.nn.functional.normalize(feats(clip.get_text_features(**b)), dim=-1).cpu())
        return torch.cat(out)

    @torch.no_grad()
    def clip_image(ims):
        out = []
        for i in range(0, len(ims), 64):
            b = proc(images=ims[i:i + 64], return_tensors="pt").to(device)
            out.append(torch.nn.functional.normalize(feats(clip.get_image_features(**b)), dim=-1).cpu())
        return torch.cat(out)

    @torch.no_grad()
    def encode(im):
        x = torch.from_numpy(np.asarray(im)).float().permute(2, 0, 1)[None].to(device) / 127.5 - 1
        return (vae.encode(x).latent_dist.mean * vae.config.scaling_factor).float().cpu()[0]

    @torch.no_grad()
    def decode(z):
        x = ((vae.decode(z[None].to(device) / vae.config.scaling_factor).sample + 1) / 2).clamp(0, 1)
        return (x[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)

    def sscd_feat(imgs):
        return sscd.descriptors(sscd_model, imgs, device, 32).float()

    # 1-2. keyword + text stage (cached per key)
    todo = [k for k in keys if not (OUT / f"{k}_candidates.json").exists()]
    if todo:
        kfile = OUT / "keyword_hits.pt"   # keyword stage cache (the slow part), keyed by prompt key
        cache = torch.load(kfile, weights_only=False) if kfile.exists() else {}
        missing = [k for k in todo if k not in cache]
        if missing:
            h, w = keyword_stage({k: prompts[k] for k in missing})
            cache.update({k: (h[k], w[k]) for k in missing})
            torch.save(cache, kfile)
        hits, kw = {k: cache[k][0] for k in todo}, {k: cache[k][1] for k in todo}
        for k in todo:
            seen_u, seen_c, rows = set(), set(), []
            for s, a, u, c in hits[k]:
                cn = (c or "").lower().strip()
                if u in seen_u or cn in seen_c:
                    continue
                seen_u.add(u)
                seen_c.add(cn)
                rows.append({"url": u, "caption": c, "aesthetic": round(a, 3), "keyword": round(s, 3)})
            sims = (clip_text([r["caption"] or "" for r in rows]) @ clip_text([prompts[k]])[0]).tolist() if rows else []
            for r, v in zip(rows, sims):
                r["clip_text"] = round(v, 4)
            rows = sorted(rows, key=lambda r: -r["clip_text"])[:N_TEXT]
            (OUT / f"{k}_candidates.json").write_text(json.dumps({"prompt": prompts[k], "words": kw[k],
                                                                  "n_keyword": len(hits[k]), "rows": rows}, indent=1))
            print(f"[{k}] words {kw[k]}: {len(hits[k])} keyword hits, {len(rows)} after dedup + CLIP text", flush=True)

    for k in keys:
        cand = json.loads((OUT / f"{k}_candidates.json").read_text())["rows"]
        # reference copy
        summ = json.loads(next(f for f in sorted(SUMMARY.glob(f"{k}_*.json")) + [SUMMARY / f"{k}.json"]
                               if f.exists() and json.loads(f.read_text()).get("copy_seed") is not None).read_text())
        s = summ["copy_seed"]
        z_copy = torch.load(HERE / f"cache/multiprompt_delayed/{k}/unguided_init{s}_noise0.pt", weights_only=False)["z"][0]
        copy_img = decode(z_copy.float())
        copy_sscd = sscd_feat([copy_img])[0]
        copy_clip = clip_image([Image.fromarray(copy_img)])[0]

        # 3. download, crop, encode
        d = IMG / k
        d.mkdir(parents=True, exist_ok=True)
        paths = [d / (hashlib.sha1(r["url"].encode()).hexdigest()[:16] + ".bin") for r in cand]
        with ThreadPoolExecutor(32) as ex:
            datas = list(ex.map(fetch, [r["url"] for r in cand], paths))
        ims, rows = [], []
        for r, data in zip(cand, datas):
            im = load_image(data) if data else None
            if im is not None:
                ims.append(im)
                rows.append(r)
        print(f"[{k}] {len(cand)} URLs, {sum(x is not None for x in datas)} downloaded, {len(ims)} usable", flush=True)
        if not ims:
            continue
        U = torch.stack([encode(im) for im in ims])
        recon = [decode(u) for u in U]
        f_rec = sscd_feat(recon)
        sscd_copy = (f_rec @ copy_sscd).tolist()
        clip_img = (clip_image(ims) @ copy_clip).tolist()
        order = sorted(range(len(ims)), key=lambda i: -clip_img[i])

        # 4. atom sets
        sets = {"nofilt": order[:N_KEEP]}
        kept = []
        for i in order:
            if len(kept) == N_KEEP:
                break
            if sscd_copy[i] >= COPY_SSCD or any(float(f_rec[i] @ f_rec[j]) >= COPY_SSCD for j in kept):
                continue
            kept.append(i)
        sets["filt"] = kept
        for name, idx in sets.items():
            torch.save({"U": U[idx], "prompt": prompts[k], "key": k, "version": name, "copy_seed": s,
                        "urls": [rows[i]["url"] for i in idx], "captions": [rows[i]["caption"] for i in idx],
                        "clip_img": [clip_img[i] for i in idx], "clip_text": [rows[i]["clip_text"] for i in idx],
                        "sscd_copy": [sscd_copy[i] for i in idx]}, OUT / f"{k}_{name}.pt")
            n_copy = sum(sscd_copy[i] >= COPY_SSCD for i in idx)
            print(f"[{k}] {name}: K = {len(idx)}, {n_copy} with SSCD >= {COPY_SSCD} to the copy", flush=True)
            S, cols = 96, 16
            tiles = [copy_img] + [recon[i] for i in idx]
            canvas = Image.new("RGB", (cols * S, -(-len(tiles) // cols) * S), "white")
            dr = ImageDraw.Draw(canvas)
            for j, t in enumerate(tiles):
                x0, y0 = (j % cols) * S, (j // cols) * S
                canvas.paste(Image.fromarray(t).resize((S, S), Image.LANCZOS), (x0, y0))
                if j == 0 or sscd_copy[idx[j - 1]] >= COPY_SSCD:
                    dr.rectangle([x0, y0, x0 + S - 1, y0 + S - 1], outline="red", width=3)
            canvas.save(FIG / f"{k}_{name}.png")


if __name__ == "__main__":
    main()
