"""Prepare or join the reconstructed 500-row balanced UV production run."""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from run_labeling import AI_FIELDS, PROTOCOL, read_csv, save_json, write_csv

UV_CLASSES = (
    ("없음", "해당 없음"), ("있음", "긍정"), ("있음", "부정"),
    ("있음", "중립 및 혼재"), ("판단 불가", "해당 없음"),
)
ROW_FIELDS = ("comment_id", "video_id", "domain", "video_title", "comment_raw", "comment_ko", "popularity_rank")
CONTEXT_FIELDS = ("AI_scope_recorded", "human_scope_recorded", "unknown_or_caveat")
URL = re.compile(r"https?://\S+|www\.\S+", re.I)
EMAIL = re.compile(r"[\w.\-+]+@[\w.\-]+\.[A-Za-z]{2,}")
MENTION = re.compile(r"(?<!\w)@[\w.\-]+")


def redact(text):
    return MENTION.sub("[비식별]", EMAIL.sub("[비식별]", URL.sub("[비식별]", text)))


def row_id(comment_id):
    return "uv" + hashlib.sha256(("UV20261129|" + comment_id).encode("utf-8")).hexdigest()[:16]


def uv_input(row):
    return {
        "row_id": row_id(row["comment_id"]), "video_id": row["video_id"],
        "domain": row["domain"], "video_title": row["video_title"],
        "comment_raw": redact(row["comment_raw"]), "comment_ko": redact(row["comment_ko"]),
    }


def label(row):
    return tuple(row[field] for field in AI_FIELDS)


def by_video_and_rank(row):
    return row["video_id"], int(row["popularity_rank"]), row["comment_id"]


def prepare(args):
    # The RNG algorithm follows the surviving OOF preparer. The original production
    # example ordering is not recoverable from the available report.
    import numpy as np

    gold = sorted(read_csv(args.gold, (*ROW_FIELDS, *AI_FIELDS), {"domain": "category"}), key=by_video_and_rank)
    targets = sorted(read_csv(args.targets, ROW_FIELDS, {"domain": "category"}), key=by_video_and_rank)
    if len(gold) != 750 or len(targets) != 500:
        raise ValueError("Expected exactly 750 human rows and 500 targets")
    if {row["comment_id"] for row in gold} & {row["comment_id"] for row in targets}:
        raise ValueError("Gold and target IDs overlap")
    if set(map(label, gold)) != set(UV_CLASSES):
        raise ValueError("The human labels must use all five valid joint classes")
    target_videos = Counter(row["video_id"] for row in targets)
    gold_videos = Counter(row["video_id"] for row in gold)
    if target_videos.keys() != gold_videos.keys() or len(target_videos) != 25 or (
        set(target_videos.values()), set(gold_videos.values())
    ) != ({20}, {30}):
        raise ValueError("Expected 25 videos with 30 human rows and 20 targets each")
    for video in target_videos:
        for rows, ranks in ((gold, set(range(1, 31))), (targets, set(range(31, 51)))):
            if {int(row["popularity_rank"]) for row in rows if row["video_id"] == video} != ranks:
                raise ValueError("Gold and target ranks must be 1–30 and 31–50 for each video")

    with args.context.open(encoding="utf-8-sig", newline="") as stream:
        contexts = {}
        for row in csv.DictReader(stream):
            if row["video_id"] in contexts:
                raise ValueError("Duplicate video context ID")
            contexts[row["video_id"]] = {field: row[field] for field in CONTEXT_FIELDS}
    if not target_videos.keys() <= contexts.keys():
        raise ValueError("Some video context rows are missing")

    rng = np.random.default_rng(42)
    chosen = []
    for joint_class in sorted(UV_CLASSES):
        candidates = [index for index, row in enumerate(gold) if label(row) == joint_class]
        if len(candidates) < 6:
            raise ValueError("Every joint class needs at least 6 examples")
        chosen.extend(rng.choice(candidates, 6, replace=False).tolist())
    rng.shuffle(chosen)
    examples = [
        {**uv_input(gold[index]), **{field: gold[index][field] for field in AI_FIELDS}}
        for index in chosen
    ]
    if len({row_id(row["comment_id"]) for row in gold + targets}) != 1250:
        raise ValueError("Opaque ID collision")

    output = args.out / "blind_inputs"
    if output.exists():
        raise ValueError("Use a new output directory to avoid replacing previously frozen batches")
    manifest = []
    for number, start in enumerate(range(0, len(targets), 20), 1):
        rows = [uv_input(row) for row in targets[start:start + 20]]
        folder = f"balanced_few_shot/final/batch_{number:02}"
        directory = output / folder
        directory.mkdir(parents=True)
        data = {
            "method": "balanced_few_shot", "fold": 0, "batch": number,
            "video_context": {
                video: contexts[video] for video in sorted({row["video_id"] for row in rows + examples})
            },
            "examples": examples, "evaluation_rows": rows,
        }
        input_file = directory / "input.json"
        save_json(input_file, data)
        (directory / "prompt.txt").write_bytes((PROTOCOL / "uv_prompt.txt").read_bytes())
        (directory / "schema.json").write_bytes((PROTOCOL / "uv_schema.json").read_bytes())
        manifest.append({
            "method": data["method"], "fold": data["fold"], "batch": number,
            "relative_path": folder, "n": len(rows),
            "sha256": hashlib.sha256(input_file.read_bytes()).hexdigest(),
        })
    save_json(output / "manifest.json", manifest)
    write_csv(args.out / "row_id_map.csv", [
        {"comment_id": row["comment_id"], "row_id": row_id(row["comment_id"])} for row in targets
    ], ("comment_id", "row_id"))
    write_csv(args.out / "example_manifest.csv", [
        {"selection_order": order, "comment_id": gold[index]["comment_id"], **{
            field: gold[index][field] for field in AI_FIELDS
        }} for order, index in enumerate(chosen, 1)
    ], ("selection_order", "comment_id", *AI_FIELDS))
    print("Prepared 25 balanced batches, 500 targets, and 30 fixed examples.")


def collect(args):
    mapping = read_csv(args.mapping, ("comment_id", "row_id"))
    expected = {row["row_id"]: row["comment_id"] for row in mapping}
    if len(mapping) != 500 or len(expected) != 500:
        raise ValueError("Expected a one-to-one map of 500 target IDs")
    predictions = {}
    for number in range(1, 26):
        file = args.predictions / f"balanced_few_shot/final/batch_{number:02}/predictions.json"
        data = json.loads(file.read_text(encoding="utf-8-sig"))["predictions"]
        if len(data) != 20:
            raise ValueError(f"Batch {number} must contain 20 predictions")
        for row in data:
            opaque = row["row_id"]
            if opaque not in expected or opaque in predictions or label(row) not in UV_CLASSES:
                raise ValueError(f"Unexpected ID, duplicate prediction, or invalid label in batch {number}")
            predictions[opaque] = {field: row[field] for field in AI_FIELDS}
    if expected.keys() != predictions.keys():
        raise ValueError("Some targets have no prediction")
    write_csv(args.out, [
        {"comment_id": expected[opaque], **predictions[opaque]} for opaque in expected
    ], ("comment_id", *AI_FIELDS))
    print("Joined 500 UV predictions to the original comment IDs.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("prepare")
    build.add_argument("--gold", type=Path, required=True)
    build.add_argument("--targets", type=Path, required=True)
    build.add_argument("--context", type=Path, required=True)
    build.add_argument("--out", type=Path, required=True)
    join = commands.add_parser("collect")
    join.add_argument("--mapping", type=Path, required=True)
    join.add_argument("--predictions", type=Path, required=True)
    join.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args)
    else:
        collect(args)


if __name__ == "__main__":
    main()
