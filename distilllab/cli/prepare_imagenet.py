"""Prepare ImageNet-1k (ILSVRC2012) from the Hugging Face Hub as class folders for the `imagenet1k` dataset.

  # evaluation only: the 50,000 official validation images (~6.7 GB of parquet shards)
  docker/run.sh python scripts/prepare_imagenet.py --split validation
  # training images (~147 GB), when needed
  docker/run.sh python scripts/prepare_imagenet.py --split train

The dataset is gated: accept its terms on https://huggingface.co/datasets/ILSVRC/imagenet-1k with your own
account, then either `export HF_TOKEN=...` on the host or run `docker/run.sh hf auth login` once. The token is
never written to the repository. ImageNet's terms allow non-commercial research use only.

Output: <root>/val/<wnid>/*.JPEG (or <root>/train/...), the layout of configs/datasets/imagenet1k.yaml, plus
<root>/<val|train>.manifest.json (source repo and commit, shard sha256, image counts). The JPEG bytes are written
unchanged. An existing output directory is never overwritten; the work happens in a hidden .partial directory
that is renamed at the end.
"""
from __future__ import annotations

import argparse
import ast
import datetime as dt
import hashlib
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

_OUT_DIR = {"validation": "val", "train": "train"}
_EXPECTED = {"validation": 50_000, "train": 1_281_167}


def sha256_file(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def hub_wnids(classes_py: str) -> list[str]:
    """wnids in label order from the dataset's classes.py (an ordered dict literal IMAGENET2012_CLASSES)."""
    tree = ast.parse(classes_py)
    for node in ast.walk(tree):  # a dict literal, or OrderedDict({...}) / OrderedDict([(wnid, name), ...])
        if isinstance(node, ast.Dict):
            keys = node.keys
        elif isinstance(node, ast.List) and node.elts and all(isinstance(e, ast.Tuple) for e in node.elts):
            keys = [e.elts[0] for e in node.elts]
        else:
            continue
        try:
            wnids = [ast.literal_eval(k) for k in keys]
        except ValueError:
            continue
        if len(wnids) == 1000 and all(isinstance(w, str) and w.startswith("n") for w in wnids):
            return wnids
    raise ValueError("could not find the 1000 wnids in classes.py")


def convert_shards(shards: list[Path], wnids: list[str], out: Path, split: str) -> Counter:
    """Write every image of the parquet shards to out/<wnid>/<file name>; returns images per wnid."""
    import pyarrow.parquet as pq

    counts: Counter = Counter()
    made: set[str] = set()
    n = 0
    for shard in shards:
        for batch in pq.ParquetFile(shard).iter_batches(columns=["image", "label"], batch_size=256):
            for img, label in zip(batch.column("image").to_pylist(), batch.column("label").to_pylist()):
                if not 0 <= label < len(wnids):
                    raise ValueError(f"{shard.name}: label {label} outside 0..{len(wnids) - 1}")
                wnid = wnids[label]
                d = out / wnid
                if wnid not in made:
                    d.mkdir(parents=True, exist_ok=True)
                    made.add(wnid)
                name = Path(img.get("path") or f"{split}_{n:08d}.JPEG").name
                target = d / name
                if target.exists():
                    raise FileExistsError(f"duplicate image name {target}")
                target.write_bytes(img["bytes"])
                counts[wnid] += 1
                n += 1
    return counts


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=sorted(_OUT_DIR), default="validation")
    ap.add_argument("--root", default="data/imagenet", help="dataset root (default data/imagenet in the repo)")
    ap.add_argument("--repo", default="ILSVRC/imagenet-1k")
    ap.add_argument("--revision", default="main")
    a = ap.parse_args(argv)

    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    from timm.data import ImageNetInfo

    root = Path(a.root)
    out = root / _OUT_DIR[a.split]
    manifest_path = root / f"{_OUT_DIR[a.split]}.manifest.json"
    if out.exists() or manifest_path.exists():
        print(f"error: {out} or {manifest_path} exists; refusing to overwrite", file=sys.stderr)
        return 2

    sha = HfApi().dataset_info(a.repo, revision=a.revision).sha  # pins the exact data version
    wnids = hub_wnids(Path(hf_hub_download(a.repo, "classes.py", repo_type="dataset", revision=sha)).read_text())
    if wnids != ImageNetInfo().label_names():
        print("error: the dataset's label order differs from timm's ImageNet-1k order (teacher heads)", file=sys.stderr)
        return 3
    print(f"downloading {a.repo}@{sha[:12]} data/{a.split}-*.parquet ...", flush=True)
    local = Path(snapshot_download(a.repo, repo_type="dataset", revision=sha,
                                   allow_patterns=[f"data/{a.split}-*.parquet"]))
    shards = sorted((local / "data").glob(f"{a.split}-*.parquet"))
    if not shards:
        print("error: no shards downloaded", file=sys.stderr)
        return 1

    partial = root / f".{_OUT_DIR[a.split]}.partial"
    if partial.exists():
        shutil.rmtree(partial)  # leftovers of an interrupted run of this script, never a finished split
    partial.mkdir(parents=True)
    print(f"writing {len(shards)} shards to {out} ...", flush=True)
    counts = convert_shards(shards, wnids, partial, a.split)
    total = sum(counts.values())
    if total != _EXPECTED[a.split] or len(counts) != 1000:
        print(f"error: got {total} images in {len(counts)} classes, expected {_EXPECTED[a.split]} in 1000; "
              f"left in {partial}", file=sys.stderr)
        return 4
    partial.rename(out)
    manifest = {
        "source": {"repo": a.repo, "repo_type": "dataset", "revision": sha,
                   "shards": [{"file": s.name, "bytes": s.stat().st_size, "sha256": sha256_file(s)} for s in shards]},
        "split": a.split, "directory": str(out), "images": total, "classes": len(counts),
        "images_per_class": {"min": min(counts.values()), "max": max(counts.values())},
        "label_order": "timm ImageNetInfo label_names (sorted wnids), checked against the dataset's classes.py",
        "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "license_note": "ImageNet terms: non-commercial research and educational use only.",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"done: {total} images, {len(counts)} classes -> {out}; manifest {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
