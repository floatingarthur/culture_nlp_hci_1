"""로컬 NLLB 한국어 번역. 원문, 행 순서 및 보호 구간을 보존한다."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
import sys
from typing import Any, Iterable


TARGET_LANGUAGE = "kor_Hang"
BATCH_SIZE = 28

import ctranslate2  # noqa: E402
import regex  # noqa: E402
from lingua import Language, LanguageDetectorBuilder  # noqa: E402
from tqdm import tqdm  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


ISO_TO_NLLB = {
    "af": "afr_Latn", "sq": "als_Latn", "am": "amh_Ethi", "ar": "arb_Arab",
    "hy": "hye_Armn", "az": "azj_Latn", "eu": "eus_Latn", "be": "bel_Cyrl",
    "bn": "ben_Beng", "bs": "bos_Latn", "bg": "bul_Cyrl", "ca": "cat_Latn",
    "zh": "zho_Hans", "hr": "hrv_Latn", "cs": "ces_Latn", "da": "dan_Latn",
    "nl": "nld_Latn", "en": "eng_Latn", "eo": "epo_Latn", "et": "est_Latn",
    "fi": "fin_Latn", "fr": "fra_Latn", "ka": "kat_Geor", "de": "deu_Latn",
    "el": "ell_Grek", "gu": "guj_Gujr", "he": "heb_Hebr", "hi": "hin_Deva",
    "hu": "hun_Latn", "is": "isl_Latn", "id": "ind_Latn", "ga": "gle_Latn",
    "it": "ita_Latn", "ja": "jpn_Jpan", "kk": "kaz_Cyrl", "ko": "kor_Hang",
    "lv": "lvs_Latn", "lt": "lit_Latn", "mk": "mkd_Cyrl", "ms": "zsm_Latn",
    "mt": "mlt_Latn", "mr": "mar_Deva", "no": "nob_Latn", "fa": "pes_Arab",
    "pl": "pol_Latn", "pt": "por_Latn", "ro": "ron_Latn", "ru": "rus_Cyrl",
    "sr": "srp_Cyrl", "sk": "slk_Latn", "sl": "slv_Latn", "es": "spa_Latn",
    "sw": "swh_Latn", "sv": "swe_Latn", "tl": "tgl_Latn", "ta": "tam_Taml",
    "te": "tel_Telu", "th": "tha_Thai", "tr": "tur_Latn", "uk": "ukr_Cyrl",
    "ur": "urd_Arab", "vi": "vie_Latn", "cy": "cym_Latn",
}

DETECTION_LANGUAGES = [
    Language.ENGLISH, Language.KOREAN, Language.SPANISH, Language.PORTUGUESE,
    Language.INDONESIAN, Language.TAGALOG, Language.FRENCH, Language.GERMAN,
    Language.ITALIAN, Language.TURKISH, Language.POLISH, Language.DUTCH,
    Language.ROMANIAN, Language.CZECH, Language.HUNGARIAN, Language.VIETNAMESE,
    Language.MALAY, Language.RUSSIAN, Language.UKRAINIAN, Language.BULGARIAN,
    Language.ARABIC, Language.PERSIAN, Language.HEBREW, Language.THAI,
    Language.JAPANESE, Language.CHINESE, Language.HINDI, Language.BENGALI,
    Language.TAMIL, Language.TELUGU, Language.GREEK,
]

SPECIAL_RE = re.compile(r"https?://\S+|www\.\S+|@[\w.-]+|#[\w가-힣]+", re.IGNORECASE)
EMOJI_GRAPHEME_RE = regex.compile(
    r"\X",
    flags=regex.VERSION1,
)
EMOJI_TEST_RE = regex.compile(
    r"\p{Extended_Pictographic}|\p{Regional_Indicator}|[0-9#*]\uFE0F?\u20E3",
    flags=regex.VERSION1,
)


def read_csv(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader), list(reader.fieldnames or [])


def load_cache(cache_path: Path, previous_translated: Path | None) -> dict[str, dict[str, str]]:
    cache: dict[str, dict[str, str]] = {}
    if previous_translated is not None:
        previous, _ = read_csv(previous_translated)
        for row in previous:
            text = row.get("text_raw", "")
            translated = row.get("translated_ko", "")
            if text and translated:
                lang = "ko" if dominant_hangul(text) else "cached"
                cache[text] = {
                    "translated_ko": translated,
                    "source_lang": lang,
                    "translation_method": "previous_local_cache",
                }
    if cache_path.exists():
        with cache_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if item.get("text") is not None and item.get("translated_ko") is not None:
                    cache[item["text"]] = item
    return cache


def append_cache(handle, text: str, translated: str, source_lang: str, method: str) -> None:
    item = {
        "text": text, "translated_ko": translated, "source_lang": source_lang,
        "translation_method": method,
    }
    handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    handle.flush()


def dominant_hangul(text: str) -> bool:
    letters = re.findall(r"[^\W\d_]", text, flags=re.UNICODE)
    if not letters:
        return False
    hangul = re.findall(r"[가-힣ㄱ-ㅎㅏ-ㅣ]", text)
    return len(hangul) / len(letters) >= 0.45


def has_text(text: str) -> bool:
    return bool(re.search(r"[A-Za-z가-힣一-龥ぁ-ゟ゠-ヿА-Яа-я]", text))


def special_spans(text: str) -> list[tuple[int, int]]:
    spans = [(match.start(), match.end()) for match in SPECIAL_RE.finditer(text)]
    for match in EMOJI_GRAPHEME_RE.finditer(text):
        if EMOJI_TEST_RE.search(match.group()):
            spans.append((match.start(), match.end()))
    spans.sort()
    merged: list[tuple[int, int]] = []
    for start, end in spans:
        if merged and start < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def split_protected(text: str) -> list[tuple[bool, str]]:
    """번역할 일반 텍스트와 그대로 둘 특수 토큰을 원래 순서대로 나눈다."""
    parts: list[tuple[bool, str]] = []
    cursor = 0
    for start, end in special_spans(text):
        if cursor < start:
            parts.append((True, text[cursor:start]))
        parts.append((False, text[start:end]))
        cursor = end
    if cursor < len(text):
        parts.append((True, text[cursor:]))
    return parts or [(True, text)]


def text_for_detection(text: str) -> str:
    return " ".join(part for translatable, part in split_protected(text) if translatable).strip()


def detect_language(text: str, detector) -> tuple[str, str]:
    if dominant_hangul(text):
        return "ko", TARGET_LANGUAGE
    candidate = text_for_detection(text)
    if not has_text(candidate):
        return "und", ""
    if len(candidate.strip()) <= 25 and candidate.isascii() and re.search(r"[A-Za-z]", candidate):
        return "en", "eng_Latn"
    detected = detector.detect_language_of(candidate)
    if detected is None or detected.iso_code_639_1 is None:
        return "en", "eng_Latn"
    iso = detected.iso_code_639_1.name.lower()
    return iso, ISO_TO_NLLB.get(iso, "eng_Latn")


def split_long(text: str, max_chars: int = 520) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    pieces = re.split(r"(?<=[.!?。！？])\s+|\n+", text)
    chunks: list[str] = []
    current = ""
    for piece in pieces:
        piece = piece.strip()
        if not piece:
            continue
        while len(piece) > max_chars:
            cut = piece.rfind(" ", 0, max_chars)
            if cut < max_chars // 2:
                cut = max_chars
            if current:
                chunks.append(current)
                current = ""
            chunks.append(piece[:cut].strip())
            piece = piece[cut:].strip()
        candidate = f"{current} {piece}".strip()
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = piece
    if current:
        chunks.append(current)
    return chunks or [text]


def batched(items: list[Any], size: int) -> Iterable[list[Any]]:
    for start in range(0, len(items), size):
        yield items[start:start + size]


def decode_result(tokenizer, result) -> str:
    tokens = result.hypotheses[0]
    if tokens and tokens[0] == TARGET_LANGUAGE:
        tokens = tokens[1:]
    return tokenizer.decode(tokenizer.convert_tokens_to_ids(tokens), skip_special_tokens=True).strip()


def translate_batch(translator, tokenizer, texts: list[str], source_lang: str) -> list[str]:
    tokenizer.src_lang = source_lang
    token_rows = [tokenizer.convert_ids_to_tokens(tokenizer.encode(text)) for text in texts]
    try:
        results = translator.translate_batch(
            token_rows, target_prefix=[[TARGET_LANGUAGE] for _ in texts],
            beam_size=1, max_decoding_length=512,
        )
        return [decode_result(tokenizer, result) for result in results]
    except Exception:
        outputs: list[str] = []
        for text, tokens in zip(texts, token_rows):
            try:
                result = translator.translate_batch(
                    [tokens], target_prefix=[[TARGET_LANGUAGE]], beam_size=1,
                    max_decoding_length=512,
                )[0]
                outputs.append(decode_result(tokenizer, result) or text)
            except Exception:
                outputs.append(text)
        return outputs


def translate_missing(texts, cache, cache_path, model_dir, tokenizer_dir):
    detector = LanguageDetectorBuilder.from_languages(*DETECTION_LANGUAGES).with_low_accuracy_mode().build()
    jobs: dict[str, list[tuple[str, int, int, str, str, str]]] = defaultdict(list)
    # 원문별 조각 목록: (번역 여부, 원문 또는 번역 결과)
    parts: dict[str, list[list[Any]]] = {}
    source_iso: dict[str, str] = {}

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as cache_handle:
        for text in texts:
            if text in cache:
                continue
            iso, nllb = detect_language(text, detector)
            if iso == "ko" or not nllb:
                method = "original_korean" if iso == "ko" else "no_translatable_text"
                append_cache(cache_handle, text, text, iso, method)
                cache[text] = {
                    "translated_ko": text, "source_lang": iso,
                    "translation_method": method,
                }
                continue

            source_iso[text] = iso
            parts[text] = []
            for translatable, piece in split_protected(text):
                part_index = len(parts[text])
                parts[text].append([translatable, piece, []])
                if not translatable or not has_text(piece):
                    continue
                leading = piece[: len(piece) - len(piece.lstrip())]
                trailing = piece[len(piece.rstrip()):]
                core = piece.strip()
                chunks = split_long(core)
                parts[text][part_index][2] = [None] * len(chunks)
                for chunk_index, chunk in enumerate(chunks):
                    jobs[nllb].append((
                        text, part_index, chunk_index, chunk,
                        leading if chunk_index == 0 else "",
                        trailing if chunk_index == len(chunks) - 1 else "",
                    ))

        total = sum(len(group) for group in jobs.values())
        print(f"TRANSLATION_JOBS={total:,} cached={len(cache):,}")
        if total == 0:
            return cache
        translator = ctranslate2.Translator(
            str(model_dir), device="cpu", compute_type="int8",
            inter_threads=1, intra_threads=10,
        )
        tokenizer = AutoTokenizer.from_pretrained(
            str(tokenizer_dir), src_lang="eng_Latn", local_files_only=True,
        )
        progress = tqdm(total=total, desc="Translating", unit="segment", mininterval=5)

        for nllb, group in sorted(jobs.items(), key=lambda pair: -len(pair[1])):
            group.sort(key=lambda job: len(job[3]))
            for batch in batched(group, BATCH_SIZE):
                outputs = translate_batch(translator, tokenizer, [job[3] for job in batch], nllb)
                completed: set[str] = set()
                for (owner, part_index, chunk_index, _chunk, leading, trailing), output in zip(batch, outputs):
                    slots = parts[owner][part_index][2]
                    slots[chunk_index] = f"{leading}{output}{trailing}"
                    if all(
                        (not translatable) or (not has_text(original)) or all(value is not None for value in translations)
                        for translatable, original, translations in parts[owner]
                    ):
                        completed.add(owner)

                for owner in completed:
                    rebuilt: list[str] = []
                    for translatable, original, translations in parts[owner]:
                        if translatable and has_text(original):
                            rebuilt.append(" ".join(str(value) for value in translations))
                        else:
                            rebuilt.append(original)
                    translated = "".join(rebuilt) or owner
                    iso = source_iso[owner]
                    append_cache(cache_handle, owner, translated, iso, "local_nllb")
                    cache[owner] = {
                        "translated_ko": translated, "source_lang": iso,
                        "translation_method": "local_nllb",
                    }
                    del parts[owner]
                progress.update(len(batch))
        progress.close()
    return cache


def emoji_clusters(text: str) -> list[str]:
    return [match.group() for match in EMOJI_GRAPHEME_RE.finditer(text) if EMOJI_TEST_RE.search(match.group())]


def write_translated(output: Path, rows: list[dict[str, str]], fields: list[str], cache: dict[str, dict[str, str]]) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    added = ["detected_language", "translation_method", "translated_ko"]
    out_fields = [field for field in fields if field not in added] + added
    temp = output.with_suffix(".tmp.csv")
    with temp.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=out_fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            item = cache[row.get("text_raw", "")]
            out = dict(row)
            out.update({
                "detected_language": item.get("source_lang", ""),
                "translation_method": item.get("translation_method", ""),
                "translated_ko": item.get("translated_ko", row.get("text_raw", "")),
            })
            writer.writerow(out)
    temp.replace(output)
    return output


def verify_translated(path: Path, expected_rows: int) -> dict[str, Any]:
    rows, fields = read_csv(path)
    blanks = sum(1 for row in rows if row.get("text_raw") and not row.get("translated_ko"))
    emoji_mismatch = sum(1 for row in rows if emoji_clusters(row.get("text_raw", "")) != emoji_clusters(row.get("translated_ko", "")))
    return {
        "rows": len(rows), "expected_rows": expected_rows,
        "required_columns": all(name in fields for name in ("detected_language", "translation_method", "translated_ko")),
        "blank_translations": blanks, "emoji_mismatch_rows": emoji_mismatch,
        "passed": len(rows) == expected_rows and blanks == 0 and emoji_mismatch == 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--tokenizer-dir", required=True, type=Path)
    parser.add_argument("--cache", type=Path, help="기본값은 출력 CSV 옆의 JSONL입니다.")
    parser.add_argument("--previous-translated", type=Path, help="로컬에 보유한 과거 번역 CSV")
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("원본과 번역 출력은 서로 다른 경로를 지정하세요.")
    rows, fields = read_csv(args.input)
    if not rows or "text_raw" not in fields:
        parser.error("text_raw 열이 있는 비어 있지 않은 CSV가 필요합니다.")
    cache_path = args.cache or args.output.with_suffix(".cache.jsonl")
    cache = load_cache(cache_path, args.previous_translated)
    texts = list(dict.fromkeys(row["text_raw"] or "" for row in rows))
    # 과거 캐시에서 이모지가 달라진 항목만 다시 번역한다.
    for text in texts:
        item = cache.get(text)
        if item and emoji_clusters(text) != emoji_clusters(item["translated_ko"]):
            del cache[text]
    cache = translate_missing(texts, cache, cache_path, args.model_dir, args.tokenizer_dir)
    write_translated(args.output, rows, fields, cache)
    result = verify_translated(args.output, len(rows))
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
