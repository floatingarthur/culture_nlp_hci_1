"""Generate artificial CSVs for an offline smoke test of the study code."""

from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import random


DOMAINS = (
    ("음악·아이돌", "리듬과 편곡", "rhythm and arrangement"),
    ("드라마", "대사와 연기", "dialogue and acting"),
    ("광고", "디자인과 메시지", "design and message"),
    ("캐릭터·오락", "캐릭터와 움직임", "characters and movement"),
    ("정보전달", "설명과 근거", "explanation and evidence"),
)
STANCES = (
    ("긍정", "자연스러운", "색감 표현이 인상적이다", "smooth", "the lighting is impressive"),
    ("부정", "부자연스러운", "저작권 문제가 걱정된다", "awkward", "copyright needs attention"),
    ("중립 및 혼재", "흥미로운", "편집은 매끄럽지만 소리가 아쉽다", "interesting", "good editing but weak audio"),
)
DIMS = ("quality", "authenticity", "trust", "immersion", "social_concern")
LABELS = (*DIMS, "ai_evaluation", "ai_stance")
SAMPLE = ("comment_id", "video_id", "domain", "video_title", "comment_raw", "comment_ko",
          "language", "comment_type", "like_count", "popularity_rank")
PROVENANCE = ("label_source", "ai_label_source")
CONTEXT = ("video_id", "domain", "AI_scope_recorded", "human_scope_recorded",
           "unknown_or_caveat", "source")
TRANSLATED = ("comment_id", "video_id", "content_category", "video_title", "video_url",
              "text_raw", "translated_ko", "detected_language", "parent_id", "like_count",
              "published_at", "comment_type", "translation_method")


def write_csv(path: Path, rows: list[dict], fields: tuple[str, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def fixture(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Fixture output must be empty.")

    rng = random.Random(42)
    translated = []
    sample = []
    contexts = []
    fold_rows = []
    for domain_index, (domain, ko_topic, en_topic) in enumerate(DOMAINS):
        for video_index in range(5):
            slot = domain_index * 5 + video_index + 1
            video_id = f"zztest{slot:05d}"
            title = f"합성 예제 영상 {slot:02d}"
            contexts.append({
                "video_id": video_id, "domain": domain,
                "AI_scope_recorded": "합성 제작 설정", "human_scope_recorded": "가상의 편집 설정",
                "unknown_or_caveat": "테스트 목적으로 작성된 영상 정보",
                "source": "synthetic_fixture",
            })
            orders_with_ai = set(rng.sample(range(1, 31), 7 + slot % 4))
            orders_with_ai.update(rng.sample(range(31, 51), 5 + slot % 3))
            for rank in range(1, 58):
                cid = f"synthetic-{slot:02d}-{rank:02d}"
                lang = "en" if (rank + video_index) % 3 == 0 else "ko"
                evaluated = rank in orders_with_ai
                if evaluated:
                    eval_label = "있음"
                    stance, ko_tone, ko_opinion, en_tone, en_opinion = STANCES[(rank + slot) % 3]
                    ko = f"인공지능 영상의 {ko_topic}에서 {ko_tone} 느낌. {ko_opinion}."
                    en = f"This AI video's {en_topic} feel {en_tone}. I think {en_opinion}."
                    if rank > 30:
                        ko += " 장면 합성도 살펴봤다."
                        en += " I also checked the scene composition."
                else:
                    eval_label = "판단 불가" if rank % 7 == 0 else "없음"
                    stance = "해당 없음"
                    ko = f"이번 영상의 {ko_topic}이 기억난다."
                    en = f"I remember the {en_topic} in this video."
                ko += " 🙂" if rank % 11 == 0 else ""
                en += " 🙂" if rank % 11 == 0 else ""
                raw = en if lang == "en" else ko
                like_count = 1000 if rank >= 56 else 100 - rank // 2
                comment_type = "reply" if rank >= 56 else "top_level"
                translated.append({
                    "comment_id": cid, "video_id": video_id, "content_category": domain,
                    "video_title": title, "video_url": f"https://example.invalid/{video_id}",
                    "text_raw": raw, "translated_ko": ko, "detected_language": lang,
                    "parent_id": f"synthetic-{slot:02d}-01" if rank >= 56 else "",
                    "like_count": like_count, "published_at": "2000-01-01T00:00:00Z",
                    "comment_type": comment_type, "translation_method": "synthetic_fixture",
                })
                if rank > 50:
                    continue
                human = rank <= 30
                row = {
                    "comment_id": cid, "video_id": video_id, "domain": domain,
                    "video_title": title, "comment_raw": raw, "comment_ko": ko,
                    "language": lang, "comment_type": comment_type, "like_count": like_count,
                    "popularity_rank": rank, "label_source": "human" if human else "llm",
                    "ai_label_source": "human_review_final_synthetic" if human else "synthetic_fixture",
                    "five_dimension_source": "synthetic_fixture", "uv_status": "synthetic_fixture",
                    "ai_evaluation": eval_label, "ai_stance": stance,
                }
                for dim in DIMS:
                    row[dim] = rng.choice((0, 0, 1, 2, 3, 4, 5))
                sample.append(row)
                if human:
                    fold_rows.append({**row, "category": domain, "fold": video_index + 1})

    sample.sort(key=lambda row: (row["domain"], row["video_id"], row["popularity_rank"]))
    human_rows = [row for row in sample if row["label_source"] == "human"]
    machine_rows = [row for row in sample if row["label_source"] == "llm"]
    human_ids = {row["comment_id"] for row in human_rows}
    work_rows = [
        {**row, "analysis_status": "complete"} if row["comment_id"] in human_ids else
        {**row, **dict.fromkeys((*LABELS, *PROVENANCE), ""), "analysis_status": "five_dimensions_pending"}
        for row in sample
    ]
    data = output / "data"
    final_fields = (*SAMPLE, *DIMS, "label_source", "five_dimension_source",
                    "ai_evaluation", "ai_stance", "ai_label_source", "uv_status")
    write_csv(output / "raw" / "comments_translated_ko.csv", translated, TRANSLATED)
    write_csv(data / "input_1250.csv", sample, final_fields)
    write_csv(data / "reference_analysis_input.csv", sample, final_fields)
    write_csv(data / "analysis_working_1250.csv", work_rows, (*SAMPLE, *LABELS, *PROVENANCE, "analysis_status"))
    write_csv(data / "top50_selected_1250.csv", sample, SAMPLE)
    write_csv(data / "additional_inputs_500.csv", machine_rows, SAMPLE)
    write_csv(data / "gold_final_750_v1.csv", human_rows, (*SAMPLE, *LABELS, *PROVENANCE))
    write_csv(data / "gold_labels.csv", human_rows, ("comment_id", *LABELS))
    write_csv(data / "gold_labels_750.csv", human_rows, ("comment_id", "video_id", *LABELS))
    write_csv(data / "gold_inputs_750.csv", human_rows, SAMPLE)
    write_csv(data / "five_dimension_predictions_500.csv", machine_rows, ("comment_id", *DIMS))
    write_csv(data / "ai_labels_500.csv", machine_rows,
              ("comment_id", "ai_evaluation", "ai_stance", "ai_label_source"))
    write_csv(data / "current_labels_1250.csv", sample,
              ("comment_id", "video_id", "domain", "popularity_rank", *LABELS, *PROVENANCE))
    write_csv(data / "fold_assignments.csv", fold_rows, ("comment_id", "category", "video_id", "fold"))
    write_csv(data / "video_context.csv", contexts, CONTEXT)
    write_csv(data / "video_context_working.csv", contexts, CONTEXT)
    write_csv(data / "original_video_comment_counts.csv",
              [{**row, "collected_top_level_count": 55} for row in contexts],
              ("video_id", "collected_top_level_count"))
    write_json(output / "logs" / "freeze_manifest.json", {
        "version": "synthetic_fixture",
        "output_sha256": {"gold_final_750_v1.csv": sha256((data / "gold_final_750_v1.csv").read_bytes()).hexdigest()},
    })
    write_json(output / "fixture_manifest.json", {
        "source": "synthetic_fixture", "seed": 42, "research_data_used": False,
        "selected": len(sample), "human_shape": len(human_rows), "model_shape": len(machine_rows),
        "total_artificial_comments": len(translated), "videos": len(contexts),
        "warning": "All rows and labels are artificial. Do not interpret results as research findings.",
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New or empty output directory")
    args = parser.parse_args()
    fixture(args.output)


if __name__ == "__main__":
    main()
