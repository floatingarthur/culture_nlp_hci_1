"""선정된 YouTube 영상의 모든 공개 댓글과 답글을 수집한다.

외부 패키지 없이 Python 표준 라이브러리만 사용한다. 영상별 CSV를 체크포인트로
저장하므로 중간에 할당량이 끝나도 완료된 영상은 다음 실행에서 다시 요청하지 않는다.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
import os
import re
from pathlib import Path
import random
import sys
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen

# Windows PowerShell의 기본 cp949 콘솔에서도 영상 제목의 이모지를 안전하게 출력한다.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


API_BASE = "https://www.googleapis.com/youtube/v3"
QUOTA_BUDGET = 9_800

FIELDS = [
    "source_sheet", "content_category", "candidate_title",
    "video_id", "video_url", "video_title", "channel_title",
    "video_published_at", "api_reported_comment_count",
    "comment_id", "parent_id", "comment_type", "author_display_name",
    "author_channel_id", "text_raw", "published_at", "updated_at",
    "like_count", "reply_count", "collected_at",
]


class ApiError(RuntimeError):
    """YouTube API 오류 사유와 HTTP 상태를 함께 보존한다."""

    def __init__(self, status: int, reason: str, message: str):
        super().__init__(f"HTTP {status} {reason}: {message}")
        self.status = status
        self.reason = reason


class QuotaTracker:
    """이번 실행에서 사용한 list 요청 수를 추적한다."""

    def __init__(self, budget: int):
        self.budget = budget
        self.calls = 0

    def consume(self) -> None:
        if self.calls >= self.budget:
            raise ApiError(403, "localQuotaBudgetReached", "안전 호출 예산에 도달했습니다.")
        self.calls += 1


def load_env(path: Path) -> dict[str, str]:
    """keys.env를 읽되 키 값은 화면이나 로그에 출력하지 않는다."""
    values: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def load_manifest(path: Path) -> list[dict[str, str]]:
    """선정 영상 목록을 읽고 영상 ID 중복과 탭별 5개 조건을 검증한다."""
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    ids = [row["video_id"].strip() for row in rows]
    if any(not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id) for video_id in ids):
        raise ValueError("올바르지 않은 YouTube video_id가 있습니다.")
    for row, video_id in zip(rows, ids):
        row["video_id"] = video_id
    if len(ids) != len(set(ids)):
        raise ValueError("selected_videos.csv에 중복 video_id가 있습니다.")
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["source_sheet"]] = counts.get(row["source_sheet"], 0) + 1
    invalid = {name: count for name, count in counts.items() if count != 5}
    if invalid or len(rows) != 25:
        raise ValueError(f"탭별 선정 수가 5개가 아닙니다: total={len(rows)}, counts={counts}")
    return rows


def api_get(resource: str, params: dict[str, Any], api_key: str, quota: QuotaTracker) -> dict[str, Any]:
    """YouTube Data API를 호출하며 일시 오류는 지수 백오프로 재시도한다."""
    query = dict(params)
    query["key"] = api_key
    url = f"{API_BASE}/{resource}?{urlencode(query)}"
    for attempt in range(6):
        quota.consume()
        try:
            with urlopen(url, timeout=45) as response:
                return json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            payload = exc.read().decode("utf-8", errors="replace")
            reason = "httpError"
            message = payload[:500]
            try:
                detail = json.loads(payload).get("error", {})
                message = detail.get("message", message)
                errors = detail.get("errors", [])
                reason = errors[0].get("reason", reason) if errors else reason
            except json.JSONDecodeError:
                pass
            if exc.code in {429, 500, 502, 503, 504} and attempt < 5:
                time.sleep(min(32, 2 ** attempt) + random.random())
                continue
            raise ApiError(exc.code, reason, message.replace(api_key, "[redacted]")) from None
        except (URLError, TimeoutError) as exc:
            if attempt < 5:
                time.sleep(min(32, 2 ** attempt) + random.random())
                continue
            raise RuntimeError(f"YouTube API 네트워크 오류: {type(exc).__name__}") from None
    raise RuntimeError("YouTube API 재시도 한도를 초과했습니다.")


def video_info(item: dict[str, Any], manifest: dict[str, str]) -> dict[str, Any]:
    snippet = item.get("snippet", {})
    statistics = item.get("statistics", {})
    return {
        **manifest,
        "video_title": snippet.get("title", ""),
        "channel_title": snippet.get("channelTitle", ""),
        "video_published_at": snippet.get("publishedAt", ""),
        "api_reported_comment_count": int(statistics.get("commentCount", 0)),
    }


def author_channel_id(snippet: dict[str, Any]) -> str:
    value = snippet.get("authorChannelId", "")
    return value.get("value", "") if isinstance(value, dict) else str(value or "")


def comment_row(comment: dict[str, Any], info: dict[str, Any], parent_id: str, collected_at: str) -> dict[str, Any]:
    snippet = comment.get("snippet", {})
    is_reply = bool(parent_id)
    return {
        "source_sheet": info["source_sheet"],
        "content_category": info["content_category"],
        "candidate_title": info["candidate_title"],
        "video_id": info["video_id"],
        "video_url": info["video_url"],
        "video_title": info["video_title"],
        "channel_title": info["channel_title"],
        "video_published_at": info["video_published_at"],
        "api_reported_comment_count": info["api_reported_comment_count"],
        "comment_id": comment.get("id", ""),
        "parent_id": parent_id,
        "comment_type": "reply" if is_reply else "top_level",
        "author_display_name": snippet.get("authorDisplayName", ""),
        "author_channel_id": author_channel_id(snippet),
        "text_raw": snippet.get("textOriginal", snippet.get("textDisplay", "")),
        "published_at": snippet.get("publishedAt", ""),
        "updated_at": snippet.get("updatedAt", ""),
        "like_count": int(snippet.get("likeCount", 0)),
        "reply_count": 0,
        "collected_at": collected_at,
    }


def collect_all_replies(parent_id: str, info: dict[str, Any], api_key: str, quota: QuotaTracker, collected_at: str) -> dict[str, dict[str, Any]]:
    """부모 댓글의 답글을 끝 페이지까지 수집하고 ID 기준으로 중복을 제거한다."""
    rows: dict[str, dict[str, Any]] = {}
    page_token = ""
    while True:
        params: dict[str, Any] = {
            "part": "snippet", "parentId": parent_id, "maxResults": 100,
            "textFormat": "plainText",
        }
        if page_token:
            params["pageToken"] = page_token
        payload = api_get("comments", params, api_key, quota)
        for item in payload.get("items", []):
            row = comment_row(item, info, parent_id, collected_at)
            rows[row["comment_id"]] = row
        page_token = payload.get("nextPageToken", "")
        if not page_token:
            return rows


def collect_video(info: dict[str, Any], api_key: str, quota: QuotaTracker) -> list[dict[str, Any]]:
    """최상위 댓글 전 페이지와 모든 공개 답글을 수집한다."""
    rows: dict[str, dict[str, Any]] = {}
    page_token = ""
    collected_at = datetime.now().astimezone().isoformat()
    while True:
        params: dict[str, Any] = {
            "part": "snippet,replies", "videoId": info["video_id"],
            "maxResults": 100, "textFormat": "plainText", "order": "time",
        }
        if page_token:
            params["pageToken"] = page_token
        payload = api_get("commentThreads", params, api_key, quota)
        for thread in payload.get("items", []):
            thread_snippet = thread.get("snippet", {})
            top = thread_snippet.get("topLevelComment", {})
            top_row = comment_row(top, info, "", collected_at)
            top_row["reply_count"] = int(thread_snippet.get("totalReplyCount", 0))
            parent_id = top_row["comment_id"]
            rows[parent_id] = top_row

            embedded: dict[str, dict[str, Any]] = {}
            for reply in thread.get("replies", {}).get("comments", []):
                row = comment_row(reply, info, parent_id, collected_at)
                embedded[row["comment_id"]] = row
            rows.update(embedded)

            # 응답에 포함된 답글보다 실제 답글 수가 많을 때만 별도 목록을 요청한다.
            if top_row["reply_count"] > len(embedded):
                rows.update(collect_all_replies(parent_id, info, api_key, quota, collected_at))

        page_token = payload.get("nextPageToken", "")
        if not page_token:
            return list(rows.values())


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """CSV를 임시 파일에 완전히 쓴 뒤 교체하여 반쪽 파일을 방지한다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.csv")
    with temp.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def load_checkpoint(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def validate_videos(manifest: list[dict[str, str]], api_key: str, quota: QuotaTracker) -> dict[str, dict[str, Any]]:
    """키 유효성과 25개 영상 접근 가능 여부를 한 번의 요청으로 확인한다."""
    payload = api_get(
        "videos",
        {"part": "snippet,statistics", "id": ",".join(row["video_id"] for row in manifest), "maxResults": 50},
        api_key,
        quota,
    )
    items = {item["id"]: item for item in payload.get("items", [])}
    missing = [row["video_id"] for row in manifest if row["video_id"] not in items]
    if missing:
        raise RuntimeError(f"삭제·비공개·접근 불가 영상이 있습니다: {', '.join(missing)}")
    return items


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True, help="선정 영상 25개 CSV")
    parser.add_argument("--output-dir", type=Path, default=Path("data/local/collection"))
    parser.add_argument("--env-file", type=Path, help="기존 keys.env를 로컬에서 읽는 경우")
    parser.add_argument("--quota-budget", type=int, default=QUOTA_BUDGET)
    parser.add_argument("--validate-only", action="store_true", help="API 키와 영상 접근만 확인")
    args = parser.parse_args()

    manifest = load_manifest(args.manifest)
    api_key = os.environ.get("YOUTUBE_API_KEY", "").strip()
    if not api_key and args.env_file:
        values = load_env(args.env_file)
        api_key = values.get("YOUTUBE_API_KEY", values.get("google_cloud_api_key", "")).strip()
    if not api_key:
        parser.error("YOUTUBE_API_KEY 또는 --env-file에 YouTube Data API 키를 설정하세요.")
    if args.quota_budget < 1:
        parser.error("--quota-budget은 1 이상이어야 합니다.")

    quota = QuotaTracker(args.quota_budget)
    try:
        items = validate_videos(manifest, api_key, quota)
    except ApiError as exc:
        if exc.reason in {"keyInvalid", "ipRefererBlocked", "accessNotConfigured", "forbidden"} or exc.status == 401:
            print(f"API_KEY_INVALID reason={exc.reason}", file=sys.stderr)
        elif exc.reason in {"quotaExceeded", "dailyLimitExceeded", "rateLimitExceeded"}:
            print(f"API_QUOTA_ERROR reason={exc.reason}", file=sys.stderr)
        raise

    print(f"API_KEY_OK videos={len(items)} api_calls={quota.calls}")
    if args.validate_only:
        return 0

    checkpoint_dir = args.output_dir / "checkpoints"
    log_dir = args.output_dir / "logs"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now().astimezone().strftime("%y%m%d_%H%M%S")
    log_path = log_dir / f"{run_id}_final_comment_collection.log"

    all_rows: list[dict[str, Any]] = []
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"run_id={run_id} selected_videos={len(manifest)}\n")
        for index, selected in enumerate(manifest, start=1):
            video_id = selected["video_id"]
            checkpoint = checkpoint_dir / f"{video_id}.csv"
            if checkpoint.exists():
                rows = load_checkpoint(checkpoint)
                print(f"[{index:02d}/25] SKIP {video_id} checkpoint_rows={len(rows):,}")
                log.write(f"skip video_id={video_id} rows={len(rows)}\n")
            else:
                info = video_info(items[video_id], selected)
                print(f"[{index:02d}/25] COLLECT {video_id} {info['video_title']}", flush=True)
                try:
                    rows = collect_video(info, api_key, quota)
                except ApiError as exc:
                    if exc.reason == "commentsDisabled":
                        rows = []
                        log.write(f"comments_disabled video_id={video_id}\n")
                    else:
                        log.write(f"failed video_id={video_id} reason={exc.reason} calls={quota.calls}\n")
                        raise
                write_csv(checkpoint, rows)
                print(f"[{index:02d}/25] DONE {video_id} rows={len(rows):,} api_calls={quota.calls}", flush=True)
                log.write(f"complete video_id={video_id} rows={len(rows)} calls={quota.calls}\n")
            all_rows.extend(rows)

        raw_path = args.output_dir / f"{run_id}_comments_raw.csv"
        write_csv(raw_path, all_rows)
        log.write(f"finished videos={len(manifest)} rows={len(all_rows)} calls={quota.calls} raw={raw_path}\n")
        print(f"RAW_OUTPUT={raw_path}")
        print(f"SUMMARY videos={len(manifest)} rows={len(all_rows):,} api_calls={quota.calls}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
