import argparse
import csv
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from dataset_utils import load_boxes, load_labels

FIELDS = [
    "image_id", "path", "fractured", "body_part", "view",
    "fracture_count", "n_boxes", "hardware", "multiscan", "group_id",
]


def file_hash(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def group_identical(root: Path, records: list[dict]) -> dict[str, str]:
    by_hash: dict[str, list[str]] = defaultdict(list)
    for r in records:
        by_hash[file_hash(root / r["path"])].append(r["image_id"])

    group_of: dict[str, str] = {}
    collisions = 0
    for digest, ids in by_hash.items():
        gid = sorted(ids)[0]
        if len(ids) > 1:
            collisions += 1
            print(f"  duplicate content: {sorted(ids)} -> group {gid}")
        for image_id in ids:
            group_of[image_id] = gid
    print(f"  {len(by_hash)} unique image contents, {collisions} duplicate group(s)")
    return group_of


def group_neighbours(records: list[dict], group_of: dict[str, str]) -> dict[str, str]:
    parent = {gid: gid for gid in group_of.values()}

    def find(gid: str) -> str:
        while parent[gid] != gid:
            parent[gid] = parent[parent[gid]]
            gid = parent[gid]
        return gid

    by_number = {int(Path(r["image_id"]).stem.removeprefix("IMG")): r for r in records}
    for number, r in by_number.items():
        after = by_number.get(number + 1)
        if after and after["body_part"] == r["body_part"]:
            a, b = sorted((find(group_of[r["image_id"]]), find(group_of[after["image_id"]])))
            parent[b] = a
    merged = {image_id: find(gid) for image_id, gid in group_of.items()}
    print(f"  {len(set(merged.values()))} groups after joining consecutive image numbers")
    return merged


def stratified_split(groups: dict[str, list[dict]], ratios: tuple[float, float, float],
                     seed: int) -> dict[str, list[str]]:
    rng = random.Random(seed)
    strata: dict[tuple, list[str]] = defaultdict(list)
    for gid, members in groups.items():
        head = members[0]
        strata[(head["fractured"], head["body_part"])].append(gid)

    assignment: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for key in sorted(strata, key=lambda k: (k[0], k[1])):
        gids = sorted(strata[key])
        rng.shuffle(gids)
        n = len(gids)
        n_train = round(n * ratios[0])
        n_val = round(n * ratios[1])
        assignment["train"] += gids[:n_train]
        assignment["val"] += gids[n_train:n_train + n_val]
        assignment["test"] += gids[n_train + n_val:]
    return assignment


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/raw/FracAtlas", type=Path)
    ap.add_argument("--out", default=Path("data/splits"), type=Path)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ratios", default="0.70,0.15,0.15")
    ap.add_argument("--group-neighbours", action="store_true",
                    help="also keep consecutive image numbers of the same body part in one split; "
                         "off by default, because the published models used the split without it")
    args = ap.parse_args()

    root: Path = args.root
    if not root.exists():
        print(f"Dataset root not found: {root} - see docs/DATASET.md")
        return 1
    ratios = tuple(float(x) for x in args.ratios.split(","))
    assert abs(sum(ratios) - 1.0) < 1e-6, "ratios must sum to 1"

    records = load_labels(root)
    boxes = load_boxes(root)
    for r in records:
        r["n_boxes"] = len(boxes.get(r["image_id"], []))

    print("Hashing images to catch exact duplicates...")
    group_of = group_identical(root, records)
    if args.group_neighbours:
        group_of = group_neighbours(records, group_of)
    for r in records:
        r["group_id"] = group_of[r["image_id"]]

    groups: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        groups[r["group_id"]].append(r)

    assignment = stratified_split(groups, ratios, args.seed)

    args.out.mkdir(parents=True, exist_ok=True)
    summary = {"seed": args.seed, "ratios": list(ratios), "splits": {}}
    if args.group_neighbours:
        summary["group_neighbours"] = True
    seen_ids: dict[str, str] = {}

    for name in ("train", "val", "test"):
        rows = [r for gid in assignment[name] for r in groups[gid]]
        rows.sort(key=lambda r: r["image_id"])
        path = args.out / f"{name}.csv"
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)

        frac = sum(r["fractured"] for r in rows)
        summary["splits"][name] = {
            "images": len(rows),
            "groups": len(assignment[name]),
            "fractured": frac,
            "non_fractured": len(rows) - frac,
            "fracture_rate": round(frac / max(1, len(rows)), 4),
            "boxes": sum(r["n_boxes"] for r in rows),
            "body_parts": dict(Counter(r["body_part"] for r in rows)),
        }
        for r in rows:
            seen_ids[r["image_id"]] = name

    total = sum(s["images"] for s in summary["splits"].values())
    assert total == len(records), f"lost records: {total} != {len(records)}"
    assert len(seen_ids) == len(records), "an image landed in two splits"
    group_splits = defaultdict(set)
    for r in records:
        group_splits[r["group_id"]].add(seen_ids[r["image_id"]])
    straddling = [g for g, s in group_splits.items() if len(s) > 1]
    assert not straddling, f"duplicate content straddles splits: {straddling}"

    print(f"\n{'split':<7} {'images':>7} {'fractured':>10} {'rate':>7} {'boxes':>7}")
    for name, s in summary["splits"].items():
        print(f"{name:<7} {s['images']:>7} {s['fractured']:>10} "
              f"{s['fracture_rate'] * 100:>6.1f}% {s['boxes']:>7}")
    print(f"{'total':<7} {total:>7} "
          f"{sum(s['fractured'] for s in summary['splits'].values()):>10}")

    print("\nChecks passed: no image in two splits, no identical image across splits.")

    (args.out / "split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nWritten to {args.out}/: train.csv, val.csv, test.csv, split_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
