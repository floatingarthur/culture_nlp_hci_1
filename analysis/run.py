"""Run the study's RQ1–RQ4 analyses against a local 1,250-comment snapshot."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
DIMS = ["quality", "authenticity", "trust", "immersion", "social_concern"]
UV = ["ai_evaluation", "ai_stance"]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write_manifest(path, **data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def invoke(base, script, *args, extra_env=None):
    env = dict(os.environ, PYTHONUTF8="1", MPLBACKEND="Agg", HCI_RUN_DIR=str(base))
    if extra_env:
        env.update(extra_env)
    log = base / "logs" / f"{Path(script).stem}.log"
    print(f"Running {script}", flush=True)
    with log.open("w", encoding="utf-8") as output:
        result = subprocess.run(
            [sys.executable, str(HERE / script), *map(str, args)],
            env=env, stdout=output, stderr=subprocess.STDOUT,
        )
    if result.returncode:
        raise SystemExit(f"{script} failed. See {log}")


def all_required_files(base):
    for directory in ("data", "logs", "results", "figures", "reference"):
        (base / directory).mkdir(parents=True, exist_ok=True)


def run_acceptance(base, snapshot, input_csv, gold_csv, original_rq2):
    all_required_files(base)
    g_path = base / "data/gold_final_750_v1.csv"
    w_path = base / "data/analysis_working_1250.csv"
    r_path = base / "data/reference_analysis_input.csv"
    shutil.copyfile(gold_csv, g_path)
    shutil.copyfile(input_csv, r_path)
    working = snapshot.copy()
    working.loc[working.label_source.eq("llm"), DIMS + UV] = None
    working.to_csv(w_path, index=False, encoding="utf-8-sig")
    write_manifest(base / "logs/freeze_manifest.json", output_sha256={g_path.name: digest(g_path)})
    invoke(base, "rq1/rq1_analysis.py", "--base", base)

    r1_final = base / "data/rq1_analysis_1250.csv"
    write_manifest(base / "logs/rq1_source_manifest.json", final_input_sha256=digest(r1_final), gold_sha256=digest(g_path))
    shutil.copyfile(base / "results/RQ1_domain_mentions.csv", base / "reference/RQ1_domain_mentions.csv")
    if original_rq2:
        shutil.copyfile(original_rq2, base / "reference/RQ2_summary_original.csv")
    invoke(base, "rq2/rq2_analysis.py", "--base", base)
    invoke(base, "rq2/rq2_flow.py")


def run_ai(base, input_csv, report_selections, focus_video):
    all_required_files(base)
    shutil.copyfile(input_csv, base / "data/input_1250.csv")
    for script in ("quantitative_distribution.py", "stance_keywords.py", "plot_flow.py"):
        invoke(base, f"rq3/{script}")
    if report_selections:
        shutil.copyfile(report_selections, base / "data/report_selection.json")
        invoke(base, "rq3/build_report_evidence.py")
        invoke(
            base, "rq3/supplement_review.py",
            extra_env={"HCI_FOCUS_VIDEO": focus_video or ""},
        )
    for script in ("analyze.py", "plot.py", "plot_report_comparisons.py"):
        invoke(base, f"rq4/{script}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="1,250-row input CSV")
    parser.add_argument("--gold", required=True, type=Path, help="750-row frozen human CSV")
    parser.add_argument("--out", required=True, type=Path, help="New or empty output directory")
    parser.add_argument("--step", choices=["all", "acceptance", "ai"], default="all")
    parser.add_argument("--reference-rq2", type=Path, help="Optional independent RQ2 check table")
    parser.add_argument("--report-selections", type=Path, help="Optional RQ3 keyword selection JSON")
    parser.add_argument("--focus-video", help="Optional RQ3 music sensitivity video ID")
    args = parser.parse_args()
    snapshot = pd.read_csv(args.input)
    gold = pd.read_csv(args.gold)
    if not snapshot.comment_id.is_unique or not gold.comment_id.is_unique:
        parser.error("Each input must have unique comment_id values.")
    if snapshot.comment_id.isna().any() or gold.comment_id.isna().any():
        parser.error("Both inputs require populated comment_id values.")
    human = snapshot.loc[snapshot.label_source.eq("human")].set_index("comment_id")
    gold = gold.set_index("comment_id")
    if len(gold) != 750 or set(human.index) != set(gold.index):
        parser.error("The input must preserve the full set of 750 human IDs.")
    pd.testing.assert_frame_equal(human.loc[gold.index, DIMS + UV], gold[DIMS + UV], check_dtype=False)
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        parser.error("Output must be a new or empty directory.")
    out.mkdir(parents=True, exist_ok=True)
    if args.step in ("all", "acceptance"):
        run_acceptance(out / "acceptance", snapshot, args.input, args.gold, args.reference_rq2)
    if args.step in ("all", "ai"):
        run_ai(out / "ai", args.input, args.report_selections, args.focus_video)
    write_manifest(
        out / "run_manifest.json", input_sha256=digest(args.input),
        gold_sha256=digest(args.gold), step=args.step, n=len(snapshot),
        human_n=len(human), llm_n=int(snapshot.label_source.eq("llm").sum()),
    )


if __name__ == "__main__":
    main()
