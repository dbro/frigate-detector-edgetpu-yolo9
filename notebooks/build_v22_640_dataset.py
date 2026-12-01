#!/usr/bin/env python3
"""
Build a true 640px-longest-side NVR fine-tuning dataset (`coral17v22-640`) for retraining
COCO-640 pretrained YOLOv9-c / YOLOv9-m models for Secondlook / Frigate.

Design:
  - Labels: exact 18-class `labels_coco17a` from coral17v21_delta.dat (0 label drift).
  - Train (~53,500 images/epoch, ~52,950 unique, ALL true 640px except native 320px VIRAT/RSN crops):
      * 100% NVR / night / thermal / wildlife:
          FLIR (7,322 @ 640x512), Channel Islands (4,419 @ 512-640px), ExDark (4,071 @ 640px),
          VIRAT (1,331), LLVIP (846 @ 640px), RainSnow (776)
      * 18,000 stratified OpenImages (@ 640px): 100% of ALL `animal` (class 17) wildlife images
          + class-balanced sampling across all other 17 classes
      * 18,000 stratified COCO (@ 640px): 100% of ALL empty background images (~9.9k)
          + class-balanced sampling across all 17 COCO classes
      * 191 human-reviewed v2.2 hard negatives (640x480, repeated 4x in train list = 764)
      * 2,000 Caltech monochrome NIR empty hard negatives (640px), strictly excluding ALL
          camera locations present in `/tmp/v22_candidates/{animal,empty}` (zero eval leakage!)
  - Val (8,853 images — 100% identical to v2.2-gold for apples-to-apples val_sources.csv, ALL @ 640px):
      COCO (4,996), OpenImages (1,631), FLIR (882), ExDark (700), Channel Islands (394), LLVIP (250)
  - surv_test (1,315 images): VIRAT (657) + RainSnow (658) from coral17v21_delta.dat.

Resumable: skips already-written valid JPEGs; safe to re-run after interruption.
"""
import concurrent.futures as cf
import glob
import gzip
import hashlib
import io
import json
import os
import random
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

OUT_DIR = Path("/tmp/coral17v22_640")
CACHE_DIR = Path("/tmp/build640_cache")
RECIPE_DIR = Path("/tmp/recipe_v3b/recipe")
DELTA_TAR = Path("/tmp/nvr_eval_bench/v21_delta/coral17v21_delta.dat")
REVIEWED_TAR = Path("/tmp/v22_reviewed_pkg/coral17v22_reviewed.dat")
CALTECH_JSON = Path("/tmp/v22_sources/caltech_images_20210113.json")

MAX_SIDE = 640
JPEG_QUALITY = 88
COCO_TARGET = 18000
OI_TARGET = 18000
N_CALTECH_NEG = 2000
REVIEWED_REPEAT = 4
SEED = 42


def save_jpg(img_bytes, dst, max_side=MAX_SIDE, quality=JPEG_QUALITY, noresize=False):
    if noresize:
        tmp = str(dst) + ".part"
        with open(tmp, "wb") as f:
            f.write(img_bytes)
        os.replace(tmp, dst)
        return
    im = Image.open(io.BytesIO(img_bytes))
    im.load()
    im = im.convert("RGB")
    if max(im.size) > max_side:
        s = max_side / max(im.size)
        im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)
    tmp = str(dst) + ".part"
    im.save(tmp, "JPEG", quality=quality)
    os.replace(tmp, dst)


_TLS = threading.local()


def _get_session():
    s = getattr(_TLS, "sess", None)
    if s is None:
        import requests
        from requests.adapters import HTTPAdapter
        s = requests.Session()
        s.headers.update({"User-Agent": "coral17-640"})
        ad = HTTPAdapter(pool_connections=64, pool_maxsize=64)
        s.mount("https://", ad)
        s.mount("http://", ad)
        _TLS.sess = s
    return s


def fetch_url(url, tries=4, timeout=25):
    urls = [url]
    if url.startswith("http://images.cocodataset.org/"):
        urls = [
            "https://s3.amazonaws.com/images.cocodataset.org/" + url[len("http://images.cocodataset.org/"):],
            url,
        ]
    sess = _get_session()
    err = None
    for t in range(tries):
        for u in urls:
            try:
                r = sess.get(u, timeout=timeout)
                if r.status_code == 200:
                    return r.content
                err = RuntimeError(f"HTTP {r.status_code}")
            except Exception as e:
                err = e
        time.sleep(0.5 + 1.5 * t)
    raise RuntimeError(f"{url}: {err}")


class SafeZip:
    def __init__(self, path):
        self.path = str(path)
        self.z = zipfile.ZipFile(self.path)
        self.lock = threading.Lock()

    def read(self, name):
        with self.lock:
            try:
                return self.z.read(name)
            except (zipfile.BadZipFile, ValueError, OSError):
                pass
        p = subprocess.run(["unzip", "-p", self.path, name.replace("[", "[[]")], capture_output=True)
        if p.returncode == 0 and p.stdout:
            return p.stdout
        raise RuntimeError(f"Failed reading {name} from {self.path}")


def read_label_classes(lbl_path):
    if not lbl_path.exists():
        return []
    txt = lbl_path.read_text().strip()
    if not txt:
        return []
    return [int(line.split()[0]) for line in txt.splitlines() if line.strip()]


def stratified_subsample(names, lbl_dir, target, keep_empty=False, keep_classes=(), seed=SEED):
    """Deterministic stratified subsample preserving all empty/priority-class images + class balance."""
    rng = random.Random(seed)
    must_keep = []
    pool_by_cls = defaultdict(list)
    pool_all = []
    for n in sorted(names):
        cls_list = read_label_classes(lbl_dir / f"{n}.txt")
        if keep_empty and len(cls_list) == 0:
            must_keep.append(n)
            continue
        if keep_classes and any(c in keep_classes for c in cls_list):
            must_keep.append(n)
            continue
        pool_all.append(n)
        for c in set(cls_list):
            pool_by_cls[c].append(n)

    selected = set(must_keep)
    if len(selected) >= target:
        return sorted(selected)

    # Round-robin across classes from rarest to most common to preserve rare-class representation
    for c in sorted(pool_by_cls.keys(), key=lambda k: len(pool_by_cls[k])):
        rng.shuffle(pool_by_cls[c])

    cls_order = sorted(pool_by_cls.keys(), key=lambda k: len(pool_by_cls[k]))
    ptrs = {c: 0 for c in cls_order}
    while len(selected) < target:
        added_any = False
        for c in cls_order:
            if len(selected) >= target:
                break
            lst = pool_by_cls[c]
            while ptrs[c] < len(lst) and lst[ptrs[c]] in selected:
                ptrs[c] += 1
            if ptrs[c] < len(lst):
                selected.add(lst[ptrs[c]])
                ptrs[c] += 1
                added_any = True
        if not added_any:
            break

    # Top up if needed
    if len(selected) < target:
        rem = [n for n in pool_all if n not in selected]
        rng.shuffle(rem)
        selected.update(rem[: target - len(selected)])

    return sorted(selected)


def step1_extract_delta_and_reviewed():
    """Extract coral17v21_delta.dat (labels + VIRAT/RSN/CI images + split lists) & v2.2 reviewed negatives."""
    marker = OUT_DIR / ".step1_done"
    if marker.exists():
        print("[step1] Already extracted delta & reviewed negatives.", flush=True)
        return

    print("[step1] Extracting coral17v21_delta.dat ...", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_ex = OUT_DIR / "_tmp_delta"
    if tmp_ex.exists():
        shutil.rmtree(tmp_ex)
    tmp_ex.mkdir()
    subprocess.run(["tar", "-xf", str(DELTA_TAR), "-C", str(tmp_ex)], check=True)
    src_root = tmp_ex / "coral17v4"
    for sub in ("images", "labels_coco17a"):
        dst = OUT_DIR / sub
        if dst.exists():
            shutil.rmtree(dst)
        shutil.move(str(src_root / sub), str(dst))
    for fn in ("train_coco17a.txt", "val_coco17a.txt", "surv_test_coco17a.txt", "data_coco17a.yaml", "build_report_coco17a.json"):
        if (src_root / fn).exists():
            shutil.copy2(src_root / fn, OUT_DIR / fn)
    shutil.rmtree(tmp_ex)

    # Also symlink labels -> labels_coco17a (YOLOv9 maps images/<split> -> labels/<split>)
    lbl_link = OUT_DIR / "labels"
    if not lbl_link.exists():
        os.symlink("labels_coco17a", lbl_link)

    # Extract v2.2 reviewed hard negatives (already 640x480)
    print("[step1] Extracting coral17v22_reviewed.dat ...", flush=True)
    subprocess.run(["tar", "-xf", str(REVIEWED_TAR), "-C", str(OUT_DIR)], check=True)
    # Copy reviewed empty labels into labels_coco17a/train_v22_reviewed if extracted under labels/
    rev_lbl_dst = OUT_DIR / "labels_coco17a" / "train_v22_reviewed"
    rev_lbl_dst.mkdir(parents=True, exist_ok=True)
    for p in (OUT_DIR / "images" / "train_v22_reviewed").glob("*.jpg"):
        (rev_lbl_dst / f"{p.stem}.txt").write_text("")

    marker.write_text("ok\n")
    print("[step1] Done.", flush=True)


def load_manifest_index():
    by_name = {}
    mdir = RECIPE_DIR / "manifests"
    for fn in sorted(os.listdir(mdir)):
        if not fn.endswith(".jsonl.gz"):
            continue
        with gzip.open(mdir / fn, "rt") as f:
            for line in f:
                r = json.loads(line)
                by_name[r["name"]] = r
    return by_name


def select_splits():
    """Return exact selected train_names (dict by src) and val_names (all 8,853)."""
    tr_all = [Path(l.strip()).stem for l in open(OUT_DIR / "train_coco17a.txt") if l.strip()]
    va_all = [Path(l.strip()).stem for l in open(OUT_DIR / "val_coco17a.txt") if l.strip()]

    def src_of(name):
        if name.startswith("coco_"): return "coco"
        if name.startswith("oi_"): return "openimages"
        if name.startswith("exdark_") or name.startswith("exd_"): return "exdark"
        if name.startswith("flir_"): return "flir"
        if name.startswith("llvip_"): return "llvip"
        if name.startswith("ci_"): return "channel_islands"
        if name.startswith("virat_"): return "virat"
        if name.startswith("rsn_"): return "rainsnow"
        return name.split("_")[0]

    tr_by_src = defaultdict(list)
    for n in tr_all:
        tr_by_src[src_of(n)].append(n)

    lbl_tr = OUT_DIR / "labels_coco17a" / "train"
    sel_coco = stratified_subsample(tr_by_src["coco"], lbl_tr, COCO_TARGET, keep_empty=True, seed=SEED)
    sel_oi = stratified_subsample(tr_by_src["openimages"], lbl_tr, OI_TARGET, keep_classes=(17,), seed=SEED)

    selected_train = []
    for s in ("flir", "channel_islands", "exdark", "virat", "llvip", "rainsnow"):
        selected_train.extend(tr_by_src[s])
    selected_train.extend(sel_coco)
    selected_train.extend(sel_oi)
    selected_train = sorted(set(selected_train))

    print("\n=== SELECTED 640px TRAIN SPLIT ===", flush=True)
    tc = Counter(src_of(n) for n in selected_train)
    for k, v in sorted(tc.items(), key=lambda kv: -kv[1]):
        print(f"  train/{k:<16}: {v:6d} (of {len(tr_by_src[k]):6d})", flush=True)
    # Count empty & class 17 in selected train
    n_empty = sum(1 for n in selected_train if len(read_label_classes(lbl_tr / f"{n}.txt")) == 0)
    n_anim = sum(1 for n in selected_train if 17 in read_label_classes(lbl_tr / f"{n}.txt"))
    print(f"  TOTAL base train : {len(selected_train)} (empty={n_empty}, with_animal17={n_anim})", flush=True)
    print(f"  TOTAL val        : {len(va_all)} (100% identical to v2.2-gold)", flush=True)
    return selected_train, va_all, src_of


def build_source_zips(tasks, by_name):
    """Extract ExDark & LLVIP images at 640px from local zips."""
    exd_zip = SafeZip(CACHE_DIR / "ExDark.zip")
    llv_zip = SafeZip(CACHE_DIR / "LLVIP.zip")
    zmap = {"exdark": exd_zip, "llvip": llv_zip}

    todo = [(sp, name) for sp, name in tasks if not (OUT_DIR / "images" / sp / f"{name}.jpg").exists()]
    if not todo:
        print("[zips] All ExDark/LLVIP images already present.", flush=True)
        return 0
    print(f"[zips] Extracting {len(todo)} ExDark/LLVIP images @ {MAX_SIDE}px ...", flush=True)
    t0 = time.time()
    fails = 0

    def one(item):
        sp, name = item
        r = by_name[name]
        data = zmap[r["src"]].read(r["zip"])
        dst = OUT_DIR / "images" / sp / f"{name}.jpg"
        save_jpg(data, dst)

    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        for i, res in enumerate(ex.map(lambda it: _safe(one, it), todo), 1):
            if res is not None:
                fails += 1
            if i % 1000 == 0 or i == len(todo):
                print(f"  [zips] {i}/{len(todo)} ({time.time()-t0:.1f}s, fails={fails})", flush=True)
    return fails


def build_channel_islands(tasks, by_name):
    """Extract missing Channel Islands images (those not already in delta) from HF parquets @ 640px."""
    todo = [(sp, name) for sp, name in tasks if not (OUT_DIR / "images" / sp / f"{name}.jpg").exists()]
    if not todo:
        print("[ci] All Channel Islands images already present.", flush=True)
        return 0
    print(f"[ci] Fetching {len(todo)} missing Channel Islands images from HF parquets ...", flush=True)
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    by_file = defaultdict(dict)
    rev = None
    for sp, name in todo:
        r = by_name[name]
        rev = r["hf"]["rev"]
        by_file[r["hf"]["file"]][r["hf"]["id"]] = (sp, name)

    done = 0
    for fn, id_map in sorted(by_file.items()):
        p = hf_hub_download("lila-bc-community/channel-islands-camera-traps", fn, repo_type="dataset", revision=rev, cache_dir=str(CACHE_DIR / "hf"))
        pf = pq.ParquetFile(p)
        for rg in range(pf.metadata.num_row_groups):
            for row in pf.read_row_group(rg, columns=["image_id", "image"]).to_pylist():
                iid = row["image_id"]
                if iid in id_map:
                    sp, name = id_map[iid]
                    dst = OUT_DIR / "images" / sp / f"{name}.jpg"
                    save_jpg(row["image"]["bytes"], dst)
                    done += 1
        print(f"  [ci] {fn}: cumulative {done}/{len(todo)}", flush=True)
    return len(todo) - done


def build_flir(tasks, by_name):
    """Fetch FLIR 640x512 thermal images from HF LibreYOLO/flir-camera-objects."""
    todo = [(sp, name) for sp, name in tasks if not (OUT_DIR / "images" / sp / f"{name}.jpg").exists()]
    if not todo:
        print("[flir] All FLIR images already present.", flush=True)
        return 0
    print(f"[flir] Downloading {len(todo)} FLIR images @ 640px via HF direct resolve ...", flush=True)
    t0 = time.time()
    fails = 0
    sem = threading.Semaphore(8)
    rl_until = [0.0]

    def one(item):
        sp, name = item
        r = by_name[name]
        hf = r["hf"]
        url = f"https://huggingface.co/datasets/{hf['repo']}/resolve/{hf['rev']}/{hf['file']}"
        for attempt in range(8):
            wait = rl_until[0] - time.time()
            if wait > 0:
                time.sleep(min(wait, 30.0))
            try:
                with sem:
                    resp = _get_session().get(url, timeout=30)
                    if resp.status_code == 429:
                        ra = float(resp.headers.get("Retry-After", "15") or 15)
                        rl_until[0] = max(rl_until[0], time.time() + min(ra, 45.0))
                        raise RuntimeError(f"HTTP 429 (retry after {ra}s)")
                    if resp.status_code != 200:
                        raise RuntimeError(f"HTTP {resp.status_code}")
                    data = resp.content
                dst = OUT_DIR / "images" / sp / f"{name}.jpg"
                save_jpg(data, dst)
                return
            except Exception as e:
                if attempt == 7:
                    raise e
                time.sleep(min(30, 2.0 * (attempt + 1)))

    with cf.ThreadPoolExecutor(max_workers=10) as ex:
        for i, res in enumerate(ex.map(lambda it: _safe(one, it), todo), 1):
            if res is not None:
                fails += 1
                if fails <= 5:
                    print(f"  [flir err] {res}", flush=True)
            if i % 1000 == 0 or i == len(todo):
                print(f"  [flir] {i}/{len(todo)} ({time.time()-t0:.1f}s, fails={fails})", flush=True)
    return fails


def build_s3_images(label, tasks, url_fn, workers=36):
    """Parallel download + 640px resize from S3 (COCO or OpenImages)."""
    todo = [(sp, name) for sp, name in tasks if not (OUT_DIR / "images" / sp / f"{name}.jpg").exists()]
    if not todo:
        print(f"[{label}] All images already present.", flush=True)
        return 0
    print(f"[{label}] Downloading {len(todo)} images @ {MAX_SIDE}px ({workers} workers) ...", flush=True)
    t0 = time.time()
    fails = 0

    def one(item):
        sp, name = item
        url, noresize = url_fn(sp, name)
        data = fetch_url(url, tries=4, timeout=25)
        dst = OUT_DIR / "images" / sp / f"{name}.jpg"
        save_jpg(data, dst, noresize=noresize)

    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        for i, res in enumerate(ex.map(lambda it: _safe(one, it), todo), 1):
            if res is not None:
                fails += 1
                if fails <= 5:
                    print(f"  [{label} err] {res}", flush=True)
            if i % 2000 == 0 or i == len(todo):
                rate = i / max(1e-3, time.time() - t0)
                print(f"  [{label}] {i}/{len(todo)} ({rate:.1f} img/s, {time.time()-t0:.0f}s, fails={fails})", flush=True)
    return fails


def build_caltech_nir_negatives():
    """Fetch N_CALTECH_NEG monochrome NIR empty hard negatives @ 640px, disjoint from eval camera locations."""
    neg_img_dir = OUT_DIR / "images" / "train_nir_neg"
    neg_lbl_dir = OUT_DIR / "labels_coco17a" / "train_nir_neg"
    neg_img_dir.mkdir(parents=True, exist_ok=True)
    neg_lbl_dir.mkdir(parents=True, exist_ok=True)

    existing = sorted(neg_img_dir.glob("*.jpg"))
    if len(existing) >= N_CALTECH_NEG - 20:
        print(f"[caltech_neg] Already have {len(existing)} Caltech NIR empty negatives.", flush=True)
        return [str(p.relative_to(OUT_DIR)) for p in existing]

    print("[caltech_neg] Loading Caltech Camera Traps metadata & excluding ALL eval camera locations ...", flush=True)
    cal = json.load(open(CALTECH_JSON))
    im_by_id = {im["id"]: im for im in cal["images"]}
    im_by_stem = {Path(im["file_name"]).stem: im for im in cal["images"]}

    # Exclude EVERY camera location that appears in our held-out animal benchmark!
    banned_locs = set()
    for d in ("/tmp/v22_candidates/animal", "/tmp/v22_candidates/empty"):
        if os.path.exists(d):
            for fn in os.listdir(d):
                st = Path(fn).stem
                if st in im_by_stem:
                    banned_locs.add(im_by_stem[st].get("location"))
    print(f"  Excluding {len(banned_locs)} eval camera locations (100% zero-leakage).", flush=True)

    empty_cat = next(c["id"] for c in cal["categories"] if c["name"] == "empty")
    img_cats = defaultdict(set)
    for a in cal["annotations"]:
        img_cats[a["image_id"]].add(a["category_id"])

    by_loc = defaultdict(list)
    for iid, cats in img_cats.items():
        if cats == {empty_cat} and iid in im_by_id:
            im = im_by_id[iid]
            loc = im.get("location")
            if loc in banned_locs:
                continue
            try:
                hr = int(im.get("date_captured", "").split(" ")[1].split(":")[0])
                if not (hr >= 20 or hr <= 5):
                    continue
            except Exception:
                continue
            by_loc[loc].append(im)

    rng = random.Random(2026)
    locs = sorted(by_loc.keys())
    for l in locs:
        rng.shuffle(by_loc[l])
    # Round-robin across non-eval locations for max camera diversity
    candidates = []
    ptrs = {l: 0 for l in locs}
    while len(candidates) < N_CALTECH_NEG * 3:
        added = False
        for l in locs:
            if ptrs[l] < len(by_loc[l]):
                candidates.append(by_loc[l][ptrs[l]])
                ptrs[l] += 1
                added = True
                if len(candidates) >= N_CALTECH_NEG * 3:
                    break
        if not added:
            break

    print(f"  Scanning up to {len(candidates)} night empty frames from {len(locs)} disjoint locations for monochrome NIR ...", flush=True)
    kept = []
    lock = threading.Lock()
    t0 = time.time()

    def try_one(im_meta):
        with lock:
            if len(kept) >= N_CALTECH_NEG:
                return
        fn = im_meta["file_name"]
        iid = im_meta["id"]
        dst = neg_img_dir / f"calneg_{iid}.jpg"
        if dst.exists():
            with lock:
                if len(kept) < N_CALTECH_NEG:
                    kept.append(str(dst.relative_to(OUT_DIR)))
            return
        url = f"https://storage.googleapis.com/public-datasets-lila/caltech-unzipped/cct_images/{fn}"
        try:
            data = fetch_url(url, tries=2, timeout=15)
            arr = np.frombuffer(data, np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is None:
                return
            # Strict monochrome NIR check
            if float(np.mean(np.abs(bgr[:, :, 0].astype(np.int16) - bgr[:, :, 2].astype(np.int16)))) >= 5.0:
                return
            with lock:
                if len(kept) >= N_CALTECH_NEG:
                    return
                kept.append(str(dst.relative_to(OUT_DIR)))
            save_jpg(data, dst)
            (neg_lbl_dir / f"calneg_{iid}.txt").write_text("")
        except Exception:
            return

    with cf.ThreadPoolExecutor(max_workers=24) as ex:
        futs = []
        for idx, meta in enumerate(candidates):
            futs.append(ex.submit(try_one, meta))
            if len(futs) >= 200:
                for f in futs:
                    f.result()
                futs.clear()
                print(f"  [caltech_neg] kept {len(kept)}/{N_CALTECH_NEG} (scanned {idx+1}, {time.time()-t0:.0f}s)", flush=True)
                if len(kept) >= N_CALTECH_NEG:
                    break
        for f in futs:
            f.result()

    kept = sorted(str(p.relative_to(OUT_DIR)) for p in neg_img_dir.glob("*.jpg"))
    print(f"[caltech_neg] Caltech disjoint Night-NIR kept: {len(kept)}", flush=True)

    # Top up to N_CALTECH_NEG using 159 disjoint Idaho Camera Traps locations (strictly excluding all 117 nir_empty eval locs!)
    if len(kept) < N_CALTECH_NEG:
        import re
        eval_locs = set()
        for p in glob.glob("/tmp/nvr_eval_bench/nir_empty/*.jpg"):
            m = re.search(r"loc_(\d+)", p)
            if m:
                eval_locs.add(str(int(m.group(1))))
        print(f"[idaho_neg] Loading Idaho metadata & excluding {len(eval_locs)} eval locations ...", flush=True)
        idaho = json.load(open("/tmp/v22_sources/idaho-camera-traps.json"))
        im_by_id = {im["id"]: im for im in idaho["images"]}
        empty_id = next(c["id"] for c in idaho["categories"] if c["name"] == "empty")
        img_cats = defaultdict(set)
        for a in idaho["annotations"]:
            img_cats[a["image_id"]].add(a["category_id"])
        by_loc = defaultdict(list)
        for iid, cats in img_cats.items():
            if cats == {empty_id} and iid in im_by_id:
                im = im_by_id[iid]
                loc = str(im.get("location", ""))
                if loc in eval_locs:
                    continue
                try:
                    hr = int(im.get("datetime", "").split(" ")[1].split(":")[0])
                    if not (hr >= 20 or hr <= 5):
                        continue
                except Exception:
                    continue
                by_loc[loc].append(im)
        rng2 = random.Random(2026)
        locs2 = sorted(by_loc.keys())
        for l in locs2:
            rng2.shuffle(by_loc[l])
        cands2 = []
        ptrs2 = {l: 0 for l in locs2}
        need = N_CALTECH_NEG - len(kept)
        while len(cands2) < need * 3:
            added = False
            for l in locs2:
                if ptrs2[l] < len(by_loc[l]):
                    cands2.append(by_loc[l][ptrs2[l]])
                    ptrs2[l] += 1
                    added = True
                    if len(cands2) >= need * 3:
                        break
            if not added:
                break
        print(f"  Scanning up to {len(cands2)} night empty frames from {len(locs2)} disjoint Idaho locations ...", flush=True)
        kept_idaho = []
        lock2 = threading.Lock()
        t1 = time.time()

        def try_idaho(im_meta):
            with lock2:
                if len(kept) + len(kept_idaho) >= N_CALTECH_NEG:
                    return
            fn = im_meta["file_name"]
            iid = im_meta["id"]
            dst = neg_img_dir / f"idaneg_{iid}.jpg"
            if dst.exists():
                with lock2:
                    if len(kept) + len(kept_idaho) < N_CALTECH_NEG:
                        kept_idaho.append(str(dst.relative_to(OUT_DIR)))
                return
            url = f"https://storage.googleapis.com/public-datasets-lila/idaho-camera-traps/public/{fn}"
            try:
                data = fetch_url(url, tries=2, timeout=15)
                arr = np.frombuffer(data, np.uint8)
                bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if bgr is None:
                    return
                if float(np.mean(np.abs(bgr[:, :, 0].astype(np.int16) - bgr[:, :, 2].astype(np.int16)))) >= 5.0:
                    return
                with lock2:
                    if len(kept) + len(kept_idaho) >= N_CALTECH_NEG:
                        return
                    kept_idaho.append(str(dst.relative_to(OUT_DIR)))
                save_jpg(data, dst)
                (neg_lbl_dir / f"idaneg_{iid}.txt").write_text("")
            except Exception:
                return

        with cf.ThreadPoolExecutor(max_workers=32) as ex:
            futs = []
            for idx, meta in enumerate(cands2):
                futs.append(ex.submit(try_idaho, meta))
                if len(futs) >= 250:
                    for f in futs:
                        f.result()
                    futs.clear()
                    print(f"  [idaho_neg] total kept {len(kept)+len(kept_idaho)}/{N_CALTECH_NEG} (scanned {idx+1}, {time.time()-t1:.0f}s)", flush=True)
                    if len(kept) + len(kept_idaho) >= N_CALTECH_NEG:
                        break
            for f in futs:
                f.result()

    kept = sorted(str(p.relative_to(OUT_DIR)) for p in neg_img_dir.glob("*.jpg"))
    print(f"[nir_neg] Final kept: {len(kept)} disjoint Night-NIR empty negatives @ 640px.", flush=True)
    return kept


def _safe(fn, arg):
    try:
        fn(arg)
        return None
    except Exception as e:
        return f"{arg}: {e}"


def main():
    t_start = time.time()
    step1_extract_delta_and_reviewed()
    by_name = load_manifest_index()
    sel_train, val_all, src_of = select_splits()

    for sp in ("train", "val"):
        (OUT_DIR / "images" / sp).mkdir(parents=True, exist_ok=True)

    # Group all (split, name) tasks by source
    by_src = defaultdict(list)
    for name in sel_train:
        by_src[src_of(name)].append(("train", name))
    for name in val_all:
        by_src[src_of(name)].append(("val", name))

    # 1. Missing Channel Islands from HF parquet
    build_channel_islands(by_src["channel_islands"], by_name)

    # 2. COCO 640px from S3 (val2017 kept native original bytes)
    def coco_url(sp, name):
        r = by_name[name]
        return r["url"], bool(r.get("noresize", False))
    build_s3_images("coco", by_src["coco"], coco_url, workers=40)

    # 3. OpenImages 640px from S3 (train from manifest, val from validation/ S3)
    def oi_url(sp, name):
        if name in by_name:
            return by_name[name]["url"], False
        oid = name[len("oi_"):]
        return f"https://open-images-dataset.s3.amazonaws.com/validation/{oid}.jpg", False
    build_s3_images("openimages", by_src["openimages"], oi_url, workers=40)

    # 4. Disjoint Caltech + Idaho Night-NIR empty hard negatives @ 640px
    cal_negs = build_caltech_nir_negatives()

    # 5. ExDark & LLVIP from local zips first (gives HF rate limit time to reset)
    for zname in ("ExDark.zip", "LLVIP.zip"):
        zp = CACHE_DIR / zname
        while not zp.exists():
            print(f"[zips] waiting for {zp} ...", flush=True)
            time.sleep(5)
    build_source_zips(by_src["exdark"] + by_src["llvip"], by_name)

    # 6. FLIR 640x512 from HF
    build_flir(by_src["flir"], by_name)

    # 7. Prune unused train labels (keeps tar fast & clean)
    sel_train_set = set(sel_train)
    pruned = 0
    for lp in (OUT_DIR / "labels_coco17a" / "train").glob("*.txt"):
        if lp.stem not in sel_train_set:
            lp.unlink()
            pruned += 1
    print(f"[cleanup] Pruned {pruned} unused train label files.", flush=True)

    # 8. Write verified train / val / surv_test lists (only existing valid images)
    tr_ok = [f"./images/train/{n}.jpg" for n in sel_train if (OUT_DIR / "images" / "train" / f"{n}.jpg").exists()]
    va_ok = [f"./images/val/{n}.jpg" for n in val_all if (OUT_DIR / "images" / "val" / f"{n}.jpg").exists()]
    rev_ok = [f"./images/train_v22_reviewed/{p.name}" for p in sorted((OUT_DIR / "images" / "train_v22_reviewed").glob("*.jpg"))]
    cal_ok = [f"./{p}" for p in cal_negs]

    full_train = tr_ok + (rev_ok * REVIEWED_REPEAT) + cal_ok
    (OUT_DIR / "train_v22_640.txt").write_text("\n".join(full_train) + "\n")
    (OUT_DIR / "val_v22_640.txt").write_text("\n".join(va_ok) + "\n")
    (OUT_DIR / "TRAIN_SIDE").write_text(f"{MAX_SIDE}\n")

    # Quick resolution & integrity audit
    sample_tr = [OUT_DIR / p.lstrip("./") for p in tr_ok[:: max(1, len(tr_ok) // 200)]]
    max_sides = []
    for p in sample_tr:
        with Image.open(p) as im:
            max_sides.append(max(im.size))
    ge500 = sum(1 for s in max_sides if s >= 500)

    meta = {
        "max_side": MAX_SIDE,
        "train_base_requested": len(sel_train),
        "train_base_present": len(tr_ok),
        "train_reviewed_unique": len(rev_ok),
        "train_reviewed_repeat": REVIEWED_REPEAT,
        "train_caltech_nir_neg": len(cal_ok),
        "train_total_rows": len(full_train),
        "val_requested": len(val_all),
        "val_present": len(va_ok),
        "sample_ge500px_pct": round(100.0 * ge500 / max(1, len(max_sides)), 1),
        "build_sec": round(time.time() - t_start, 1),
    }
    json.dump(meta, open(OUT_DIR / "build_v22_640_meta.json", "w"), indent=2)
    print("\n=== BUILD COMPLETE ===", flush=True)
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
