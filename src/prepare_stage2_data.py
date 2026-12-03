"""Prepare grouped VitaminC splits without running a model (Python standard library)."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import tempfile
from urllib.request import urlopen

REVISION = "be6febb761b0b2807687e61e0b5282e459df2fa0"
ROOT = Path(__file__).resolve().parents[1]
LABELS = ("SUPPORTS", "REFUTES", "NOT ENOUGH INFO")
FIELDS = ("unique_id", "case_id", "split", "claim", "evidence", "label")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_source(name, cache):
    path = cache / f"{name}.jsonl"
    url = f"https://huggingface.co/datasets/tals/vitaminc/resolve/{REVISION}/{name}.jsonl"
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".part")
        print(f"Downloading {name}...", flush=True)
        with urlopen(url, timeout=120) as response, temporary.open("wb") as handle:
            while chunk := response.read(1024 * 1024):
                handle.write(chunk)
        temporary.replace(path)
    rows = read_rows(path)
    groups = defaultdict(list)
    for row in rows:
        if row["label"] not in LABELS:
            raise ValueError(f"Unknown label: {row['label']}")
        groups[row["case_id"]].append(row)
    return groups, {"url": url, "sha256": sha256(path)}


def ordered_ids(ids, seed, source):
    # Hash ordering is independent of input row order and Python's random implementation.
    def key(case_id):
        value = f"{seed}:{source}:{case_id}".encode("utf-8")
        return hashlib.sha256(value).hexdigest(), case_id
    return sorted(ids, key=key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fit-groups", type=int, default=200)
    parser.add_argument("--calibration-groups", type=int, default=500)
    parser.add_argument("--test-groups", type=int, default=200)
    parser.add_argument("--cache-dir", type=Path,
                        default=Path(tempfile.gettempdir()) / "llm-abstention-vitaminc" / REVISION)
    args = parser.parse_args()
    sizes = {"fit": args.fit_groups, "calibration": args.calibration_groups,
             "test": args.test_groups}
    if any(n <= 0 for n in sizes.values()):
        parser.error("All group counts must be positive")

    baseline_paths = [ROOT / "data" / f"baseline_{name}.jsonl" for name in ("dev", "test")]
    baseline = [row for path in baseline_paths for row in read_rows(path)]
    excluded = {row["case_id"] for row in baseline}
    baseline_ids = {row["unique_id"] for row in baseline}
    dev, dev_source = load_source("dev", args.cache_dir)
    test, test_source = load_source("test", args.cache_dir)
    dev_ids = ordered_ids(set(dev) - excluded, args.seed, "dev")
    # Keep official test groups separate from the entire official dev pool.
    test_ids = ordered_ids(set(test) - excluded - set(dev), args.seed, "test")
    if len(dev_ids) < sizes["fit"] + sizes["calibration"] or len(test_ids) < sizes["test"]:
        raise ValueError("Not enough eligible groups for requested sizes")
    chosen = {
        "fit": dev_ids[:sizes["fit"]],
        "calibration": dev_ids[sizes["fit"]:sizes["fit"] + sizes["calibration"]],
        "test": test_ids[:sizes["test"]],
    }
    output = []
    selected_sources = []
    for split, ids in chosen.items():
        source = test if split == "test" else dev
        for case_id in ids:
            for row in sorted(source[case_id], key=lambda row: row["unique_id"]):
                record = {**row, "split": split}
                output.append({key: record[key] for key in FIELDS})
                selected_sources.append((split, row))

    for split, ids in chosen.items():
        assert len(ids) == sizes[split]
        assert not set(ids) & excluded, "Baseline group reused"
    for left, right in (("fit", "calibration"), ("fit", "test"), ("calibration", "test")):
        assert not set(chosen[left]) & set(chosen[right]), "Group leakage"
    assert len({r["unique_id"] for r in output}) == len(output), "Duplicate unique_id"
    assert not {r["unique_id"] for r in output} & baseline_ids, "Baseline example reused"
    assert all(set(r) == set(FIELDS) for r in output)

    counts = {}
    for split in chosen:
        rows = [r for r in output if r["split"] == split]
        labels = Counter(r["label"] for r in rows)
        assert all(labels[label] > 0 for label in LABELS), "Missing class"
        counts[split] = {"groups": len(chosen[split]), "examples": len(rows),
                         "examples_per_label": {label: labels[label] for label in LABELS},
                         "groups_per_label": {label: len({r["case_id"] for r in rows
                                                         if r["label"] == label}) for label in LABELS}}
    pages = {split: {r["page"] for s, r in selected_sources if s == split and r.get("page")}
             for split in chosen}
    baseline_pages = {r["page"] for r in baseline if r.get("page")}
    page_overlaps = {f"{a}/{b}": len(pages[a] & pages[b])
                     for a, b in (("fit", "calibration"), ("fit", "test"), ("calibration", "test"))}
    page_overlaps["test/baseline"] = len(pages["test"] & baseline_pages)

    destination = ROOT / "data/stage2_splits.jsonl"
    payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in output)
    destination.write_bytes(payload.encode("utf-8"))
    manifest = {
        "dataset": "tals/vitaminc", "revision": REVISION, "seed": args.seed,
        "selection": "SHA256(seed:source:case_id); complete groups; no label stratification",
        "sources": {"dev": dev_source, "test": test_source},
        "baseline_sha256": {path.name: sha256(path) for path in baseline_paths},
        "excluded_baseline_groups": len(excluded),
        "eligible_groups": {"dev": len(dev_ids), "test": len(test_ids)},
        "counts": counts, "case_id_overlaps": 0, "baseline_case_id_overlaps": 0,
        "duplicate_unique_ids": 0, "page_overlaps": page_overlaps,
        "output_sha256": sha256(destination),
    }
    (ROOT / "data/stage2_split_manifest.json").write_bytes(
        (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
