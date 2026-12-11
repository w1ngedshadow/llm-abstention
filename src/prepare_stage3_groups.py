"""Восстановить страницы и подготовить новые группы без запуска модели."""
import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
import unicodedata

import pandas as pd

from prepare_stage2_data import ROOT, REVISION, load_source, ordered_ids, read_rows, sha256
from ltt_thresholds import require, write_json


def page_key(page):
    # Это нормализация названия, а не разрешение перенаправлений Wikipedia.
    require(isinstance(page, str) and bool(page.strip()), "Missing Wikipedia page")
    return " ".join(unicodedata.normalize("NFC", page).replace("_", " ").split())


def restore_pages(stage2, baseline, source_rows):
    source = {}
    for row in source_rows:
        uid = row["unique_id"]
        if uid in source:
            require(source[uid] == row, "Conflicting source unique_id")
        source[uid] = row
    result = []
    for split, rows in [("stage2", stage2), *baseline.items()]:
        for row in rows:
            require(row["unique_id"] in source, "Example missing from pinned source")
            original = source[row["unique_id"]]
            for key in ["case_id", "claim", "evidence", "label"]:
                require(row[key] == original[key], f"Source mismatch: {key}")
            result.append({"unique_id": row["unique_id"], "case_id": row["case_id"],
                           "split": row["split"] if split == "stage2" else split,
                           "page": original["page"], "page_key": page_key(original["page"])})
    frame = pd.DataFrame(result)
    require(not frame.unique_id.duplicated().any(), "Repeated old example")
    require(frame.groupby("case_id").page_key.nunique().max() == 1,
            "One case contains multiple pages")
    require(frame.groupby("case_id").split.nunique().max() == 1, "Old case crosses splits")
    return frame.sort_values(["split", "case_id", "unique_id"])


def page_audit(frame):
    summary = {}
    for split, part in frame.groupby("split"):
        per_page = part.groupby("page_key").case_id.nunique()
        summary[split] = {"examples": len(part), "cases": part.case_id.nunique(),
                          "pages": len(per_page), "pages_with_multiple_cases": int((per_page > 1).sum()),
                          "max_cases_per_page": int(per_page.max())}
    overlaps = []
    for left, right in combinations(sorted(summary), 2):
        a, b = frame[frame.split == left], frame[frame.split == right]
        common = set(a.page_key) & set(b.page_key)
        overlaps.append({"left": left, "right": right, "shared_pages": len(common),
                         "left_cases_on_shared_pages": a[a.page_key.isin(common)].case_id.nunique(),
                         "right_cases_on_shared_pages": b[b.page_key.isin(common)].case_id.nunique()})
    return summary, overlaps


def fresh_groups(source_groups, old_rows, old_pages, seed, calibration_groups, test_groups):
    """Одна целая case-группа на страницу; выбор не использует метки/предсказания."""
    require(calibration_groups > 0 and test_groups > 0, "Group counts must be positive")
    old_cases = {r["case_id"] for r in old_rows}
    old_ids = {r["unique_id"] for r in old_rows}
    old_pairs = {(r["claim"], r["evidence"]) for r in old_rows}
    by_page = defaultdict(list)
    for case, rows in source_groups.items():
        pages = {page_key(r["page"]) for r in rows}
        require(len(pages) == 1 and 1 <= len(rows) <= 4, "Invalid source case")
        page = next(iter(pages))
        if case in old_cases or page in old_pages:
            continue
        if any(r["unique_id"] in old_ids or (r["claim"], r["evidence"]) in old_pairs for r in rows):
            continue
        by_page[page].append(case)
    # Оба новых split — случайное разбиение одного пула official test.
    pages = ordered_ids(by_page, seed, "stage3-pages")
    wanted = calibration_groups + test_groups
    selected, pairs = [], set()
    for page in pages:
        case = ordered_ids(by_page[page], seed, "stage3-case")[0]
        rows = source_groups[case]
        case_pairs = {(r["claim"], r["evidence"]) for r in rows}
        if case_pairs & pairs:
            continue
        selected.append((page, case))
        pairs.update(case_pairs)
        if len(selected) == wanted:
            break
    require(len(selected) == wanted, "Not enough unseen pages")
    output = []
    for index, (page, case) in enumerate(selected):
        split = "calibration" if index < calibration_groups else "test"
        for row in sorted(source_groups[case], key=lambda r: r["unique_id"]):
            output.append({key: value for key, value in {
                "unique_id": row["unique_id"], "case_id": case, "split": split,
                "page": row["page"], "page_key": page, "claim": row["claim"],
                "evidence": row["evidence"], "label": row["label"]}.items()})
    return output, len(by_page)


def write_jsonl(path, rows):
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=ROOT.parent / "tmp/vitaminc_source")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/stage3")
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--calibration-groups", type=int, default=500)
    parser.add_argument("--test-groups", type=int, default=200)
    args = parser.parse_args()
    require(not args.output_dir.exists(), "Output exists; use a new directory")
    stage2 = read_rows(ROOT / "data/stage2_splits.jsonl")
    baseline = {f"baseline_{name}": read_rows(ROOT / f"data/baseline_{name}.jsonl")
                for name in ["dev", "test"]}
    dev, dev_info = load_source("dev", args.cache_dir)
    test, test_info = load_source("test", args.cache_dir)
    original = json.loads((ROOT / "data/stage2_split_manifest.json").read_text(encoding="utf-8"))
    for name, info in [("dev", dev_info), ("test", test_info)]:
        require(info["sha256"] == original["sources"][name]["sha256"], "Source hash changed")
    source_rows = [r for source in [dev, test] for group in source.values() for r in group]
    pages = restore_pages(stage2, baseline, source_rows)
    summary, overlaps = page_audit(pages)
    old_rows = stage2 + [r for rows in baseline.values() for r in rows]
    fresh, eligible = fresh_groups(test, old_rows, set(pages.page_key), args.seed,
                                   args.calibration_groups, args.test_groups)
    args.output_dir.mkdir(parents=True)
    pages.to_csv(args.output_dir / "stage2_pages.csv", index=False)
    pd.DataFrame(overlaps).to_csv(args.output_dir / "page_overlaps.csv", index=False)
    write_json(args.output_dir / "page_audit.json", {"counts": summary, "overlaps": overlaps,
        "limitation": "No case overlap does not imply independence. Page aliases and shared topics are not resolved."})
    counts = {}
    for split in ["calibration", "test"]:
        rows = [r for r in fresh if r["split"] == split]
        write_jsonl(args.output_dir / f"{split}_inputs.jsonl",
                    [{k: v for k, v in r.items() if k != "label"} for r in rows])
        write_jsonl(args.output_dir / f"{split}_labels.jsonl",
                    [{k: r[k] for k in ["unique_id", "label"]} for r in rows])
        counts[split] = {"cases": len({r["case_id"] for r in rows}), "examples": len(rows),
                         "pages": len({r["page_key"] for r in rows})}
    files = {p.name: sha256(p) for p in sorted(args.output_dir.iterdir())}
    write_json(args.output_dir / "manifest.json", {"revision": REVISION, "seed": args.seed,
        "source": "official test; same unused page pool for new calibration and test",
        "sources": {"dev": dev_info, "test": test_info}, "eligible_pages": eligible,
        "selection": "SHA256 order, one whole case per page, no label stratification",
        "excluded": "All stage1/stage2 pages, case_ids, unique_ids and exact claim/evidence pairs",
        "counts": counts, "new_page_overlap": 0, "old_page_overlap": 0,
        "labels": "Separate files; not scored or inspected for class balance; not encrypted",
        "assumptions": "Distinct pages reduce dependence, but do not prove iid; no arbitrary shift guarantee",
        "files_sha256": files})
    print(json.dumps({"old": summary, "new": counts, "eligible_pages": eligible}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
