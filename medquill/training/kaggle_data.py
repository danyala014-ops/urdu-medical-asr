#!/usr/bin/env python3
"""Send only NEW YouTube data to Kaggle (user 2026-11-12: "is it compulsory to upload all data every time?").

Kaggle cannot add files to a dataset version, so the data is kept in pieces that never need re-uploading:
  audio parts   danyalahmad69/urdu-medical-youtube-speech        part 1 (version 3: 94,246 clips, 4.3 GB)
                danyalahmad69/urdu-medical-youtube-speech-p2 ...  only clips no earlier part has
  labels        danyalahmad69/urdu-medical-youtube-labels         labels_latest.jsonl: newest label + status of
                                                                  every uploaded clip (~30 MB), overrides the parts
medquill/training/train_omni_kaggle.py (load_youtube_speech) reads all attached parts plus labels_latest.jsonl.

    python -m medquill.training.kaggle_data            # new part (if >= MIN_NEW clips are new) + labels, wait until ready
    python -m medquill.training.kaggle_data --dry-run  # only say what would be uploaded
Parts are listed in data_yt/kaggle_parts.json; each new part is added to the notebook's kernel-metadata.json.
Needs no training run; the next pushed run uses whatever is ready.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from medquill.paths import ROOT, DATA_YT, VENV_BIN

DATA = DATA_YT
DS = DATA / "dataset"
PARTS_FILE = DATA / "kaggle_parts.json"
LABELS_DIR = DATA / "kaggle_labels"
KERNEL_META = DATA / "kaggle_round5_kernel" / "kernel-metadata.json"
USER = "danyalahmad69"
LABELS_SLUG = f"{USER}/urdu-medical-youtube-labels"
KAGGLE = str(VENV_BIN / "kaggle")
MIN_NEW = 500  # fewer new clips than this: no new part yet (labels are still updated)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def kaggle(*args):
    out = subprocess.run([KAGGLE, *args], capture_output=True, text=True)
    text = "\n".join(l for l in (out.stdout + out.stderr).splitlines()
                     if "Warning" not in l and "%|" not in l)
    return out.returncode, text.strip()


def wait_ready(slug):
    print(f"  waiting until Kaggle has processed {slug} ...", flush=True)
    time.sleep(60)
    for _ in range(240):  # up to 8 h
        code, text = kaggle("datasets", "status", slug)
        if "ready" in text:
            print(f"  {slug}: ready", flush=True)
            return
        time.sleep(120)
    sys.exit(f"{slug} still not ready after 8 h: {text}")


def parts():
    if not PARTS_FILE.exists():  # part 1 = the Round 8 upload
        write_parts([{"slug": f"{USER}/urdu-medical-youtube-speech", "folder": "data_yt/kaggle_youtube_v3"}])
    return json.loads(PARTS_FILE.read_text())


def write_parts(p):
    PARTS_FILE.write_text(json.dumps(p, indent=1) + "\n")


def attach(slug):
    # both accounts' notebooks (2026-11-16: second account danyalahmad786); ./train.sh --check then says
    # whether the new dataset still has to be shared with the other account
    for path in (KERNEL_META, DATA / "kaggle_fawad_kernel" / "kernel-metadata.json"):
        if not path.exists():
            continue
        meta = json.loads(path.read_text())
        if slug not in meta["dataset_sources"]:
            meta["dataset_sources"].append(slug)
            path.write_text(json.dumps(meta, indent=1) + "\n")
            print(f"  notebook {meta['id']} now attaches {slug}")
    print(f"  share it with the other account (Can view): https://www.kaggle.com/datasets/{slug}/settings")


def new_part(dry):
    done = parts()
    uploaded = set()
    for p in done:
        uploaded |= {c["id"] for c in read_jsonl(ROOT / p["folder"] / "clips.jsonl")}
    labels = {r["id"]: r for r in read_jsonl(DS / "labels.jsonl")}
    new = [c for c in read_jsonl(DS / "clips.jsonl")
           if c["id"] not in uploaded and labels.get(c["id"], {}).get("status") == "ok"
           and (DS / c["audio"]).exists()]
    hours = sum(c["seconds"] for c in new) / 3600
    print(f"Audio: {len(uploaded):,} clips already on Kaggle in {len(done)} part(s); {len(new):,} new ok clips ({hours:.1f} h)")
    if len(new) < MIN_NEW:
        print(f"  fewer than {MIN_NEW}: no new part this time")
        return uploaded
    n = len(done) + 1
    slug = f"{USER}/urdu-medical-youtube-speech-p{n}"
    folder = DATA / f"kaggle_part{n}"
    if dry:
        print(f"  would upload {folder.name} as {slug}")
        return uploaded | {c["id"] for c in new}
    folder.mkdir(exist_ok=True)
    for c in new:
        dst = folder / c["audio"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            os.link(DS / c["audio"], dst)
    write_jsonl(folder / "clips.jsonl", new)
    write_jsonl(folder / "labels.jsonl", [{"id": c["id"], "text": labels[c["id"]]["text"], "status": "ok"} for c in new])
    (folder / "dataset-metadata.json").write_text(json.dumps(
        {"title": f"urdu-medical-youtube-speech-p{n}", "id": slug, "licenses": [{"name": "other"}]}))
    print(f"  uploading part {n} ({len(new):,} clips) as {slug} ...", flush=True)
    code, text = kaggle("datasets", "create", "-p", str(folder), "--dir-mode", "zip")
    print("  " + text.splitlines()[-1] if text else "", flush=True)
    if code:
        sys.exit(f"upload of part {n} failed:\n{text}")
    wait_ready(slug)
    write_parts(done + [{"slug": slug, "folder": str(folder.relative_to(ROOT))}])
    attach(slug)
    return uploaded | {c["id"] for c in new}


def upload_labels(ids, dry):
    rows = [{"id": r["id"], "text": r["text"], "status": r["status"]}
            for r in read_jsonl(DS / "labels.jsonl") if r["id"] in ids]
    LABELS_DIR.mkdir(exist_ok=True)
    body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    digest = hashlib.sha256(body.encode()).hexdigest()
    stamp = DATA / "kaggle_labels.sha256"  # outside the folder, so it is not uploaded
    ok = sum(r["status"] == "ok" for r in rows)
    print(f"Labels: {len(rows):,} clips ({ok:,} ok)")
    if stamp.exists() and stamp.read_text().strip() == digest:
        print("  unchanged since the last upload: nothing to send")
        return
    if dry:
        print(f"  would upload labels_latest.jsonl ({len(body.encode()) / 1e6:.0f} MB) to {LABELS_SLUG}")
        return
    (LABELS_DIR / "labels_latest.jsonl").write_text(body, encoding="utf-8")
    (LABELS_DIR / "dataset-metadata.json").write_text(json.dumps(
        {"title": "urdu-medical-youtube-labels", "id": LABELS_SLUG, "licenses": [{"name": "other"}]}))
    exists = kaggle("datasets", "status", LABELS_SLUG)[1].find("ready") >= 0
    print(f"  uploading labels_latest.jsonl ({'new version' if exists else 'new dataset'}) ...", flush=True)
    code, text = (kaggle("datasets", "version", "-p", str(LABELS_DIR), "-m", time.strftime("labels %Y-%m-%d %H:%M"))
                  if exists else kaggle("datasets", "create", "-p", str(LABELS_DIR)))
    if code:
        sys.exit(f"labels upload failed:\n{text}")
    wait_ready(LABELS_SLUG)
    stamp.write_text(digest)
    attach(LABELS_SLUG)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    ids = new_part(a.dry_run)
    upload_labels(ids, a.dry_run)
    print("Done." + ("" if a.dry_run else " The next training run uses this data."))


if __name__ == "__main__":
    main()
