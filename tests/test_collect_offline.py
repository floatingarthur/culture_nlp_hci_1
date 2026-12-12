"""Check comment and reply pagination with a small mocked YouTube response."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from unittest.mock import patch


def comment(comment_id, likes):
    return {
        "id": comment_id,
        "snippet": {"likeCount": likes, "textOriginal": "Synthetic",
                    "authorChannelId": {"value": "mock-channel"}},
    }


def thread(parent, likes, replies, reply_count):
    return {
        "snippet": {"topLevelComment": comment(parent, likes), "totalReplyCount": reply_count},
        "replies": {"comments": replies},
    }


def check(collector_path: Path):
    spec = spec_from_file_location("study_collect", collector_path)
    collector = module_from_spec(spec)
    spec.loader.exec_module(collector)
    metadata = dict.fromkeys(collector.FIELDS, "") | {
        "video_id": "zztest00001", "video_title": "Synthetic video",
    }
    responses = {
        ("commentThreads", ""): {
            "items": [thread("p1", 3, [comment("r1", 1)], 3), thread("p2", 5, [comment("r4", 6)], 1)],
            "nextPageToken": "thread2",
        },
        ("commentThreads", "thread2"): {"items": [thread("p3", 7, [], 0)]},
        ("comments", ""): {"items": [comment("r1", 1), comment("r2", 10)], "nextPageToken": "reply2"},
        ("comments", "reply2"): {"items": [comment("r2", 10), comment("r3", 11)]},
    }
    seen = []

    def mock_api(resource, params, _api_key, _quota):
        assert params["maxResults"] == 100
        if resource == "comments":
            assert params["parentId"] == "p1"
        key = resource, params.get("pageToken", "")
        seen.append(key)
        return responses[key]

    with patch.object(collector, "api_get", side_effect=mock_api):
        data = collector.collect_video(metadata, "fake", None)
    rows = {row["comment_id"]: row for row in data}
    assert len(rows) == len(data) == 7
    assert len(seen) == 4
    assert all(rows[comment_id]["parent_id"] == "p1" for comment_id in ("r1", "r2", "r3"))
    assert rows["r4"]["parent_id"] == "p2"
    assert rows["r3"]["like_count"] == 11
    assert rows["p1"]["reply_count"] == 3 and rows["p3"]["parent_id"] == ""
    assert all(row["video_title"] == "Synthetic video" for row in rows.values())
    print("PASS: two thread pages, two reply pages, and seven unique rows with parent IDs and likes.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default = Path(__file__).resolve().parents[1] / "collection" / "collect.py"
    parser.add_argument("--collector", type=Path, default=default)
    check(parser.parse_args().collector)


if __name__ == "__main__":
    main()
