# AI 생성 문화콘텐츠의 댓글 수용 양상

문화콘텐츠와자연어처리 1조의 논문 분석 코드다. YouTube 댓글 수집, 한국어 번역, 상위 댓글 표본 구성, Codex CLI 라벨링, 검증과 RQ1–RQ4 집계 순으로 구성했다.

## 1. 설치와 공개 예제 실행

Python 3.11 이상을 사용한다. 한글 그림 재현에는 NanumGothic, Noto Sans CJK KR 또는 Windows 맑은 고딕이 필요하다.

```sh
git clone https://github.com/floatingarthur/culture_nlp_hci_1.git
cd culture_nlp_hci_1
python -m venv .venv
```

Windows PowerShell에서는 `& .\.venv\Scripts\Activate.ps1`을 실행한다. macOS/Linux에서는 `source .venv/bin/activate`를 실행한다.

```sh
python -m pip install -r requirements.txt
python data/make_fixture.py --output runs/fixture
python tests/test_collect_offline.py
python labeling/test_run_labeling.py
python analysis/run.py --input runs/fixture/data/input_1250.csv --gold runs/fixture/data/gold_final_750_v1.csv --out runs/fixture_analysis
```

합성 예제는 25개 영상과 인간·LLM 구분을 모사한 1,250개 댓글을 생성한다. 댓글, 영상과 점수 모두 실행 검사용 가상 데이터다. 명령은 새 출력 경로에서 실행한다. 분석 결과는 `runs/fixture_analysis`의 `acceptance` 및 `ai` 폴더에 생성된다.

## 2. 수집 및 번역

수집기는 YouTube Data API v3의 `videos.list`, `commentThreads.list`, `comments.list`를 사용한다. 최상위 댓글의 다음 페이지와 누락된 답글 페이지를 순회하고, 댓글 ID로 중복을 제거한다. 영상별 체크포인트로 완료한 영상을 재요청하지 않고 이어서 수집할 수 있다.

팀이 접근할 수 있는 선정 목록을 `data/local/selected_videos.csv`에 배치한다. 매니페스트 열은 `source_sheet,content_category,candidate_title,video_id,video_url`이며 분야별 5개씩 25개 영상이 필요하다. YouTube API 키는 현재 셸의 `YOUTUBE_API_KEY`로 설정하거나 로컬 `--env-file`로 전달한다.

```sh
python collection/collect.py --manifest data/local/selected_videos.csv --validate-only
python collection/collect.py --manifest data/local/selected_videos.csv
```

Lingua로 번역 대상을 판별한 뒤 NLLB-200 Distilled 600M을 CTranslate2 INT8 CPU로 실행한다. 번역 열을 추가하며, 이모지와 URL 등의 보호 구간을 보존한다. 모델과 캐시는 로컬에 둔다. `--input`은 실제 수집 파일명으로 바꾼다.

```sh
python -m pip install -r requirements-translation.txt
python collection/download_model.py --directory models
python collection/translate.py --input data/local/261119_002220_comments_raw.csv --output data/local/261119_002220_comments_translated_ko.csv --model-dir models/nllb-200-distilled-600M-ct2-int8 --tokenizer-dir models/nllb-200-distilled-600M-tokenizer
```

## 3. 표본 구성과 Codex CLI

25개 영상의 최상위 댓글을 좋아요 내림차순으로 정렬한다. 동률에서는 확정 인간 댓글을 우선하고 댓글 ID 순으로 정렬한다. 영상별 50개를 선정하고 확정 인간 합의 750개를 그대로 보존한다. 별도 입력이 필요한 나머지 500개를 ID로 분리한다. 구현을 원본 81,664행에 적용해 기존 보관본 1,250개의 ID와 순서가 일치하는 것을 검증했다.

```sh
python data/build_paper_sample.py --translated data/local/261119_002220_comments_translated_ko.csv --human data/local/gold_final_750_v1.csv --canonical data/local/top50_selected_1250.csv --output runs/paper_sample
```

`--predictions`로 500개에 대한 수용 차원 예측을 붙이고, `--ai-labels`로 별도의 AI 평가 여부·태도 라벨을 결합할 수 있다. 입력 스키마와 출처는 [데이터 안내](data/README.md)를 참고한다.

```sh
python labeling/run_labeling.py --mode final --inputs runs/fixture/data/top50_selected_1250.csv --gold runs/fixture/data/gold_labels_750.csv --target-csv runs/fixture/data/additional_inputs_500.csv --dry-run
```

수용 5차원은 Random Few-shot 예시 30개와 seed 42를 사용한다. 논문의 500개 점수는 과거 전체 코퍼스 라벨링에서 추출했다. 위 명령은 500개만 다시 배치하는 경로다. AI 활용 평가 여부와 태도의 후속 Balanced Few-shot 단계, OOF 검증 및 실제 CLI 실행 설정은 [라벨링 안내](labeling/README.md)에 기록했다.

## 4. 결과 재현 범위

- **RQ1·RQ2**는 확정 수용 5차원 데이터로 독립 분석표를 로컬 재생성했다. 보관된 분야별 25개 집계와 일치한다.
- **RQ3·RQ4**는 로컬 CSV를 입력받아 분야별 U/V 분포, 키워드, 방향별 관계, 민감도를 계산한다. Drive 제공 파일에서는 2026-11-27 예비 입력의 집계가 재현된다. 논문에서 사용한 2026-11-29 최종 입력과의 차이는 [데이터 안내](data/README.md)에 기록했다.
- **별도 OOF**는 수용 차원과 U/V를 구분한다. U/V는 다운로드한 과거 120배치 결과를 합쳐 3개 조건에서 각각 750건을 검증했다. 수용 5차원 집계와 U/V 실행 방법은 [검증 안내](validation/README.md)를 참고한다.

수집 댓글 81,664건의 공개용 CSV를 제공한다. 원문은 번역 전 상태이며 본문의 연락처·링크 등은 마스킹했다. 댓글과 부모 댓글 ID는 연결 관계가 유지되도록 공개용 값으로 바꿨다. 원본 식별자가 포함된 내부 스냅샷, 모델 예측 및 API 키는 로컬 입력으로 관리한다. [공개 댓글 데이터 안내](data/README.md)
