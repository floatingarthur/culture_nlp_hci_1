"""Recompute the paper's five-dimension out-of-fold validation metrics."""

import argparse
import csv
import itertools
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


DIMENSIONS = ("quality", "authenticity", "trust", "immersion", "social_concern")
METHODS = ("zero_shot", "random_few_shot", "balanced_few_shot")
BANDS = ("0", "1-2", "3", "4-5")
BAND_BY_SCORE = dict(zip(range(6), ("0", "1-2", "1-2", "3", "4-5", "4-5")))


def read_rows(path, required):
    """Keep one entry per comment ID and reject malformed input."""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = set(required) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path} is missing columns {sorted(missing)}")
        rows = {}
        for line, row in enumerate(reader, start=2):
            comment_id = row["comment_id"]
            if not comment_id or comment_id in rows:
                raise ValueError(f"Missing or repeated comment_id in {path}, row {line}")
            rows[comment_id] = (line, row)
    return rows


def read_scores(path):
    scores = {}
    for comment_id, (line, row) in read_rows(path, ("comment_id", *DIMENSIONS)).items():
        try:
            values = {dimension: int(row[dimension]) for dimension in DIMENSIONS}
        except (TypeError, ValueError):
            raise ValueError(f"Invalid score in {path}, row {line}") from None
        if not all(value in BAND_BY_SCORE for value in values.values()):
            raise ValueError(f"Score outside 0–5 in {path}, row {line}")
        scores[comment_id] = values
    return scores


def read_video_groups(path, human_labels):
    rows = read_rows(path, ("comment_id", "category", "video_id"))
    if rows.keys() != human_labels.keys():
        raise ValueError("Human labels and video metadata must have the same comment IDs")
    groups = defaultdict(lambda: defaultdict(list))
    for comment_id, (_, row) in rows.items():
        if not row["category"] or not row["video_id"]:
            raise ValueError("Video metadata contains a missing category or video ID")
        groups[row["category"]][row["video_id"]].append(comment_id)
    all_videos = {video_id for videos in groups.values() for video_id in videos}
    if len(all_videos) != 25 or len(groups) != 5:
        raise ValueError("Expected 25 distinct videos across five categories")
    for videos in groups.values():
        if len(videos) != 5 or any(len(ids) != 30 for ids in videos.values()):
            raise ValueError("Expected five videos per category and 30 comments per video")
    return groups


def pooled_f1(human, predictions):
    # Pool comments from all five dimensions before computing the four class F1 values.
    confusion = Counter(
        (BAND_BY_SCORE[labels[dimension]], BAND_BY_SCORE[predictions[key][dimension]])
        for key, labels in human.items()
        for dimension in DIMENSIONS
    )
    scores = {}
    for band in BANDS:
        true_count = sum(confusion[band, other] for other in BANDS)
        predicted_count = sum(confusion[other, band] for other in BANDS)
        denominator = true_count + predicted_count
        scores[band] = 2 * confusion[band, band] / denominator if denominator else 0.0
    return {
        "comment_dimension_pairs": sum(confusion.values()),
        "macro_f1": mean(scores.values()),
        "f1_by_score_group": scores,
        "confusion_true_by_predicted": {
            band: {other: confusion[band, other] for other in BANDS} for band in BANDS
        },
    }


def aggregate(scores, groups):
    """Compute the paper's domain mention rates and conditional score means."""
    mentions = {}
    conditional = {}
    for category, videos in groups.items():
        mentions[category] = {}
        conditional[category] = {}
        for dimension in DIMENSIONS:
            mentioned_per_video = [
                [scores[key][dimension] for key in ids if scores[key][dimension] > 0]
                for ids in videos.values()
            ]
            # Every video has 30 comments, so the pooled and equal-video mention rates coincide.
            mentions[category][dimension] = sum(map(len, mentioned_per_video)) / 150
            valid_video_means = [mean(values) for values in mentioned_per_video if values]
            conditional[category][dimension] = mean(valid_video_means) if valid_video_means else None
    return mentions, conditional


def average_ranks(values):
    ordered = sorted(values)
    return [mean(i for i, other in enumerate(ordered, start=1) if value == other) for value in values]


def spearman(left, right):
    a, b = average_ranks(left), average_ranks(right)
    a_centered = [value - mean(a) for value in a]
    b_centered = [value - mean(b) for value in b]
    denominator = math.sqrt(sum(value ** 2 for value in a_centered) * sum(value ** 2 for value in b_centered))
    if not denominator:
        return None
    return sum(x * y for x, y in zip(a_centered, b_centered)) / denominator


def compare_aggregates(human, predicted):
    human_mentions, human_scores = human
    predicted_mentions, predicted_scores = predicted
    category_rank_correlations = {}
    mention_errors = []
    conditional_errors = []
    top_dimension_matches = 0
    for category in human_mentions:
        actual = tuple(human_mentions[category].values())
        inferred = tuple(predicted_mentions[category].values())
        category_rank_correlations[category] = spearman(actual, inferred)
        top_dimensions = {index for index, rate in enumerate(actual) if rate == max(actual)}
        predicted_top = {index for index, rate in enumerate(inferred) if rate == max(inferred)}
        top_dimension_matches += bool(top_dimensions & predicted_top)
        mention_errors.extend(abs(x - y) * 100 for x, y in zip(actual, inferred))
        for dimension in DIMENSIONS:
            human_value = human_scores[category][dimension]
            predicted_value = predicted_scores[category][dimension]
            if human_value is not None and predicted_value is not None:
                conditional_errors.append(abs(human_value - predicted_value))

    evaluable_pairs = 0
    matching_pairs = 0
    for left, right in itertools.combinations(human_mentions, 2):
        for dimension in DIMENSIONS:
            actual_delta = human_mentions[left][dimension] - human_mentions[right][dimension]
            predicted_delta = predicted_mentions[left][dimension] - predicted_mentions[right][dimension]
            if actual_delta:
                evaluable_pairs += 1
                matching_pairs += actual_delta * predicted_delta > 0

    valid_correlations = [value for value in category_rank_correlations.values() if value is not None]
    return {
        "mean_spearman": mean(valid_correlations) if valid_correlations else None,
        "spearman_by_category": category_rank_correlations,
        "top_mention_dimension_matches": top_dimension_matches,
        "categories": len(human_mentions),
        "matching_between_category_directions": matching_pairs,
        "between_category_comparisons_excluding_human_ties": evaluable_pairs,
        "mention_rate_mae_percentage_points": mean(mention_errors),
        "conditional_score_mae": mean(conditional_errors) if conditional_errors else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold-labels", type=Path, required=True, help="Human-reviewed CSV with the five scores")
    parser.add_argument("--metadata", type=Path, help="Optional CSV with comment_id, category and video_id")
    parser.add_argument("--predictions-root", type=Path, required=True, help="Folder containing one subfolder per method")
    parser.add_argument("--output", type=Path, help="Write the JSON summary here, or to stdout if omitted")
    args = parser.parse_args()

    try:
        human = read_scores(args.gold_labels)
        if len(human) != 750:
            raise ValueError("Expected exactly 750 human-reviewed comments")
        groups = read_video_groups(args.metadata, human) if args.metadata else None
        human_statistics = aggregate(human, groups) if groups else None
        summary = {"comments": len(human), "dimensions": list(DIMENSIONS), "score_groups": list(BANDS), "conditions": {}}

        for method in METHODS:
            predicted = read_scores(args.predictions_root / method / "oof_predictions.csv")
            if human.keys() != predicted.keys():
                raise ValueError(f"Prediction IDs for {method} must match the human-reviewed IDs exactly")
            metrics = pooled_f1(human, predicted)
            if groups:
                metrics["downstream"] = compare_aggregates(human_statistics, aggregate(predicted, groups))
            summary["conditions"][method] = metrics
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    rendered = json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
