"""Build the paper's 25-video sample from locally held research data."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re


SCORES = ("quality", "authenticity", "trust", "immersion", "social_concern")
LABEL_FIELDS = (*SCORES, "ai_evaluation", "ai_stance")
INPUT_FIELDS = ("comment_id", "video_id", "category", "video_title",
                "comment_raw", "comment_ko", "language")
SAMPLE_FIELDS = ("comment_id", "video_id", "domain", "video_title", "comment_raw", "comment_ko",
                 "language", "comment_type", "like_count", "popularity_rank")
META_FIELDS = ("comment_id", "video_id", "comment_type", "like_count", "popularity_rank")
TRANSLATED_FIELDS = ("comment_id", "video_id", "content_category", "video_title",
                     "text_raw", "translated_ko", "detected_language", "parent_id",
                     "like_count", "comment_type")
AI_PAIRS = {
    "있음": ("긍정", "부정", "중립 및 혼재"),
    "없음": ("해당 없음",),
    "판단 불가": ("해당 없음",),
}
REDACT = re.compile(
    r"https?://[^\s<>]+|www\.[^\s<>]+|[\w.+-]+@[\w.-]+\.[a-z]{2,}|(?<![\w@])@[\w.-]+",
    re.I,
)


def read_csv(path: Path, required: tuple[str, ...]) -> dict[str, dict[str, str]]:
    """Check source files without including row identifiers or text in an error."""
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = set(required).difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path.name} is missing columns {sorted(missing)}.")
        for line, row in enumerate(reader, start=2):
            if None in row or any(row[name] is None for name in required):
                raise ValueError(f"{path.name} has a malformed CSV row at line {line}.")
            comment_id = row["comment_id"]
            if not comment_id or comment_id in rows:
                raise ValueError(f"{path.name} has an empty or repeated comment ID at line {line}.")
            rows[comment_id] = row
    return rows


def write_csv(path: Path, rows: list[dict], fields: tuple[str, ...]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def pick_samples(
    translated: dict[str, dict[str, str]], human_ids: set[str]
) -> tuple[list[dict], Counter, Counter, int]:
    by_video = defaultdict(list)
    for row in translated.values():
        if row["parent_id"]:
            if row["comment_type"] != "reply":
                raise ValueError("A row with a parent ID is not marked as a reply.")
            continue
        if row["comment_type"] != "top_level":
            raise ValueError("A row without a parent ID is not marked as top-level.")
        if not row["video_id"] or not row["content_category"]:
            raise ValueError("A top-level row is missing its video ID or category.")
        like_count = int(row["like_count"])
        if like_count < 0:
            raise ValueError("A top-level row has a negative like count.")
        category = row["content_category"]
        if category == "AI 캐릭터·오락":
            category = "캐릭터·오락"
        by_video[row["video_id"]].append({**row, "like_count": like_count, "domain": category})

    selected = []
    video_categories = Counter()
    boundary_ties = 0
    for rows in by_video.values():
        if len(rows) < 50 or len({row["domain"] for row in rows}) != 1:
            raise ValueError("Every video must have one category and at least 50 top-level comments.")
        video_categories[rows[0]["domain"]] += 1
        # The archived freeze_gold.py prioritizes the 750 existing human IDs at likes ties.
        rows.sort(key=lambda row: (-row["like_count"], row["comment_id"] not in human_ids, row["comment_id"]))
        boundary_ties += len(rows) > 50 and rows[49]["like_count"] == rows[50]["like_count"]
        selected.extend({**row, "popularity_rank": rank} for rank, row in enumerate(rows[:50], start=1))
    if len(video_categories) != 5 or set(video_categories.values()) != {5}:
        raise ValueError("Expected five videos in each of five content categories.")
    selected.sort(key=lambda row: (row["domain"], row["video_id"], row["popularity_rank"]))
    video_counts = Counter({video_id: len(rows) for video_id, rows in by_video.items()})
    return selected, video_categories, video_counts, boundary_ties


def model_input(row: dict) -> dict:
    # Match the original labeling preparation's lightweight masking.
    return {
        **row,
        "category": row["domain"],
        "comment_raw": REDACT.sub("[비식별]", row["text_raw"]),
        "comment_ko": REDACT.sub("[비식별]", row["translated_ko"]),
        "language": row["detected_language"],
    }


def label_fields(rows: dict[str, dict[str, str]], description: str, *, check_scores=True, check_ai=True) -> None:
    for index, row in enumerate(rows.values(), start=1):
        if check_scores and any(row[name] not in {"0", "1", "2", "3", "4", "5"} for name in SCORES):
            raise ValueError(f"Invalid dimension score in {description}, row {index}.")
        if check_ai and row["ai_stance"] not in AI_PAIRS.get(row["ai_evaluation"], ()):
            raise ValueError(f"Invalid AI evaluation/stance pair in {description}, row {index}.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--translated", type=Path, required=True)
    parser.add_argument("--human", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, help="Five-dimension predictions for the 500 targets")
    parser.add_argument("--ai-labels", type=Path, help="Separately finalized AI evaluation and stance labels")
    parser.add_argument("--canonical", type=Path, help="Optional CSV with the archived 1,250 comment IDs")
    parser.add_argument("--output", type=Path, required=True, help="New or empty output directory")
    args = parser.parse_args()

    translated = read_csv(args.translated, TRANSLATED_FIELDS)
    human = read_csv(args.human, ("comment_id", *LABEL_FIELDS))
    label_fields(human, "human labels")
    selected, video_categories, video_counts, boundary_ties = pick_samples(translated, set(human))
    selected_ids = {row["comment_id"] for row in selected}
    top30_ids = {row["comment_id"] for row in selected if row["popularity_rank"] <= 30}
    if human.keys() != top30_ids:
        raise ValueError("The 750 human IDs must match the first 30 ranks in every video.")
    if args.canonical:
        canonical = read_csv(args.canonical, ("comment_id",))
        if canonical.keys() != selected_ids:
            raise ValueError(f"Canonical sample differs by {len(canonical.keys() ^ selected_ids)} comment IDs.")

    inputs = [model_input(row) for row in selected]
    targets = [row for row in inputs if row["comment_id"] not in human]
    merged = []
    if bool(args.ai_labels) and not args.predictions:
        parser.error("--ai-labels requires --predictions.")
    if args.predictions:
        predictions = read_csv(args.predictions, ("comment_id", *SCORES))
        target_ids = {row["comment_id"] for row in targets}
        if predictions.keys() & human.keys() or not target_ids <= predictions.keys():
            raise ValueError("Predictions overlap human IDs or leave selected targets unlabeled.")
        label_fields({key: predictions[key] for key in target_ids}, "selected predictions", check_ai=False)
        ai_names = ("ai_evaluation", "ai_stance", "ai_label_source")
        ai_labels = read_csv(args.ai_labels, ("comment_id", *ai_names)) if args.ai_labels else {}
        if args.ai_labels:
            if not target_ids <= ai_labels.keys():
                raise ValueError("The separate AI label file must cover all selected machine targets.")
            label_fields({key: ai_labels[key] for key in target_ids}, "AI labels", check_scores=False)
            if any(not ai_labels[key]["ai_label_source"] for key in target_ids):
                raise ValueError("Each separate AI label must identify its source.")
            for key in human.keys() & ai_labels.keys():
                if any(human[key][name] != ai_labels[key][name] for name in ai_names[:2]):
                    raise ValueError("A separate AI label conflicts with the frozen human labels.")

        for row in inputs:
            comment_id = row["comment_id"]
            source, labels = ("human", human) if comment_id in human else ("llm", predictions)
            ai_values = human[comment_id] if source == "human" else ai_labels.get(comment_id, {})
            ai_source = ai_values.get("ai_label_source", "human" if source == "human" else "")
            status = "five_dimensions_ready_uv_pending" if not ai_source else "complete"
            merged.append({**row, **{name: labels[comment_id][name] for name in SCORES},
                           **{name: ai_values.get(name, "") for name in ai_names[:2]},
                           "label_source": source, "ai_label_source": ai_source, "analysis_status": status})

    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error("--output must be empty so archived research files are never overwritten.")
    write_csv(args.output / "sample_inputs.csv", inputs, INPUT_FIELDS)
    write_csv(args.output / "top50_selected_1250.csv", inputs, SAMPLE_FIELDS)
    write_csv(args.output / "additional_inputs_500.csv", targets, SAMPLE_FIELDS)
    write_csv(args.output / "labeling_targets.csv", targets, INPUT_FIELDS)
    write_csv(args.output / "comment_metadata.csv", selected, META_FIELDS)
    write_csv(args.output / "original_video_comment_counts.csv",
              [{"video_id": key, "collected_top_level_count": value}
               for key, value in sorted(video_counts.items())], ("video_id", "collected_top_level_count"))
    if merged:
        filename = "paper_sample_1250.csv" if args.ai_labels else "analysis_working_1250.csv"
        write_csv(args.output / filename, merged,
                  (*SAMPLE_FIELDS, *LABEL_FIELDS, "label_source", "ai_label_source", "analysis_status"))
    summary = {
        "translated_rows": len(translated),
        "top_level_rows": sum(not row["parent_id"] for row in translated.values()),
        "sample_rows": len(selected),
        "human_labels": len(human),
        "llm_targets": len(targets),
        "llm_labels_joined": len(targets) if merged else 0,
        "llm_ai_labels_joined": len(targets) if args.ai_labels else 0,
        "videos": len(video_counts),
        "videos_per_category": dict(video_categories),
        "videos_with_tied_likes_at_cutoff": boundary_ties,
        "canonical_ids_verified": bool(args.canonical),
    }
    (args.output / "sample_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=True))


if __name__ == "__main__":
    main()
