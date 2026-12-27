#!/usr/bin/env python3
"""Start the next Kaggle training run on whichever account has the most GPU time left (user 2026-11-16:
"make sure the sharing between these accounts of data and model doesn't take much time and is easy").

Nothing is copied between the accounts: each notebook attaches the other account's datasets and notebook
output directly on Kaggle (medquill/training/train_omni_kaggle.py continues from the attached model furthest along the plan).
The only manual step is sharing on the website, once per dataset / notebook; this script checks it and
prints the exact links when something is not shared yet.

    python -m medquill.training.kaggle_train --check   # quota of both accounts + is everything shared? (sends nothing)
    python -m medquill.training.kaggle_train           # the same checks, then push the run (only after the user said "start it")
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from medquill.paths import DATA_YT, VENV_BIN

KAGGLE = str(VENV_BIN / "kaggle")
SCRIPT = Path(__file__).with_name("train_omni_kaggle.py")
FULL_RUN_H = 10.5   # training limit of a normal run
OVERHEAD_H = 1.2    # setup + saving + safety margin on top of the training limit
MIN_RUN_H = 2.0     # less training time than this is not worth a run

ACCOUNTS = [  # (user, kernel folder, credentials: None = the default ~/.kaggle)
    ("danyalahmad69", DATA_YT / "kaggle_round5_kernel", None),
    ("danyalahmad786", DATA_YT / "kaggle_fawad_kernel", Path.home() / ".kaggle_fawad"),
]


def kaggle(cred, *args):
    env = dict(os.environ)
    if cred:
        env["KAGGLE_CONFIG_DIR"] = str(cred)
        env["KAGGLE_API_TOKEN"] = (cred / "access_token").read_text().strip()
    out = subprocess.run([KAGGLE, *args], capture_output=True, text=True, env=env)
    return out.returncode, "\n".join(l for l in (out.stdout + out.stderr).splitlines() if "Warning" not in l)


def gpu_left(cred):
    _, text = kaggle(cred, "quota")
    m = re.search(r"GPU\s+\S+\s+([\d.]+)h", text)
    return float(m[1]) if m else 0.0


def missing_access(user, cred, meta):
    """Resources of the OTHER account that this account cannot read yet: [(kind, slug)]."""
    missing = []
    for slug in meta["dataset_sources"]:
        owner = slug.split("/")[0]
        if owner != user and owner in {u for u, _, _ in ACCOUNTS}:
            code, _ = kaggle(cred, "datasets", "files", slug, "--page-size", "1")
            if code:
                missing.append(("dataset", slug))
    for slug in meta.get("kernel_sources", []):
        owner = slug.split("/")[0]
        if owner != user:
            code, text = kaggle(cred, "kernels", "status", slug)
            if code or "Cannot access" in text or "denied" in text:
                missing.append(("notebook", slug))
    return missing


def share_help(missing, user):
    print(f"\nNot shared with {user} yet. Sign in as the OWNER of each one, open the link, add {user} "
          f"with 'Can view', keep it Private, Save:")
    for kind, slug in missing:
        if kind == "dataset":
            print(f"  https://www.kaggle.com/datasets/{slug}/settings   (scroll to 'Sharing')")
        else:
            print(f"  https://www.kaggle.com/code/{slug}   (button 'Share', top right)")


def sync_notebook(folder, limit_h):
    py = SCRIPT.read_text(encoding="utf-8")
    py = re.sub(r"^TIME_LIMIT_HOURS = [\d.]+ *#", f"TIME_LIMIT_HOURS = {limit_h:<4} #", py, count=1, flags=re.M)
    nb_path = folder / "train.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    nb["cells"][0]["source"] = py.splitlines(keepends=True)
    nb_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")


def main():
    check_only = "--check" in sys.argv
    running = []
    rows = []
    for user, folder, cred in ACCOUNTS:
        meta = json.loads((folder / "kernel-metadata.json").read_text())
        _, status = kaggle(cred, "kernels", "status", meta["id"])
        busy = "RUNNING" in status or "QUEUED" in status
        left = gpu_left(cred)
        print(f"{user:16} GPU left {left:5.2f} h   notebook {meta['id'].split('/')[1]}: "
              f"{status.split('status')[-1].strip(' \"') if 'status' in status else 'not created yet'}")
        if busy:
            running.append(user)
        rows.append((left, user, folder, cred, meta))
    if running:
        print(f"\nA run is still going on {', '.join(running)}: wait until it is COMPLETE (one run at a time, "
              "each continues from the previous one).")
        return
    left, user, folder, cred, meta = max(rows, key=lambda r: r[0])
    train_h = min(FULL_RUN_H, round(left - OVERHEAD_H, 1))
    if train_h < MIN_RUN_H:
        print(f"\nNo account has enough GPU time ({left:.2f} h at most). Both reset on Saturday 05:00 PKT.")
        return
    missing = missing_access(user, cred, meta)
    print(f"\nNext run: {user}, {train_h} h of training"
          + ("" if train_h == FULL_RUN_H else f" (shortened: only {left:.2f} GPU h left)"))
    if missing:
        share_help(missing, user)
        sys.exit(1)
    print("  everything it needs is shared with it")
    if check_only:
        print("(--check: nothing pushed)")
        return
    sync_notebook(folder, train_h)
    code, text = kaggle(cred, "kernels", "push", "-p", str(folder))
    print(text)
    if code:
        sys.exit("push failed")
    me = meta["id"]
    if me not in meta.get("kernel_sources", []):  # from now on it also continues from its own output
        meta["kernel_sources"].append(me)
        (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
