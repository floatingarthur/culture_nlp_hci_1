# Codex CLI 댓글 라벨링

수용 차원 5개의 라벨링과 인간 합의 댓글 750개의 교차검증을 재현하는 코드다. 응답마다 품질, 진정성, 신뢰, 몰입, 사회적 우려에 대해 0–5 정수 점수를 검증한다. 당시 응답에는 잠정 AI 평가 여부와 태도도 들어갔다. 논문 분석의 5차원 점수를 재생성할 때는 `acceptance_predictions.csv`를 사용한다.

## 입력과 실행

Python 3.9 이상을 사용한다. 실행기는 Python 표준 라이브러리만 사용한다.

- 댓글 CSV에 `comment_id`, `video_id`, `category` 또는 `domain`, `video_title`, `comment_raw`, `comment_ko`, `language`가 필요하다. 본문과 번역문의 URL, 이메일, 사용자 멘션은 기존 정규식으로 가린다.
- 인간 합의 CSV에는 `comment_id`, `quality`, `authenticity`, `trust`, `immersion`, `social_concern`이 필요하다.
- 대상 댓글 CSV에는 `comment_id`가 필요하다. 논문 표본의 경우 영상별 상위 50개에서 인간 합의 30개씩을 제외한 500개다.
- OOF 재현에는 인간 합의 댓글의 `comment_id`와 영상 그룹별 `fold`(1–5)가 필요하다. 각 영상은 한 fold에만 속한다.

```sh
python labeling/test_run_labeling.py
python labeling/run_labeling.py --mode final --inputs top50_selected_1250.csv --gold gold_labels_750.csv --target-csv additional_inputs_500.csv --dry-run
python labeling/run_labeling.py --mode random_few_shot --inputs gold_inputs_750.csv --gold gold_labels_750.csv --folds fold_assignments.csv --dry-run
```

`--dry-run`은 입력, 예시 선택, 배치 구성 및 프롬프트 생성을 로컬에서 검증한다. 소규모 실호출에는 `--dry-run`을 `--execute --output runs/labeling --limit-batches 1`로 바꾼다. 전체 대상은 같은 출력 경로에 `--limit-batches`를 빼고 재개한다. 실호출에는 Codex CLI와 해당 모델을 사용할 수 있는 ChatGPT 로그인이 필요하다. 기본 모델은 `gpt-6.2-sol`, 추론 설정은 `xhigh`다. 한 번에 시작하는 독립 세션 수는 `--workers`로 지정한다. 계정 제한에 걸리면 실행 중인 배치까지 기록하고 처리를 멈춘다.

실행 결과는 출력 경로 아래 `checkpoints/`, `run_config.json`, `progress.json`, `execution_log.jsonl`, `failed_comments.csv` 및 예측 CSV에 저장된다. 같은 입력 순서, 모델, 프롬프트, CLI 버전으로 재실행하면 검증된 체크포인트부터 이어 간다. 실행 환경을 바꾸는 경우 별도의 출력 경로를 지정한다. 강제 종료로 `run.lock`이 남았으면 작업 프로세스가 종료되었음을 확인한 뒤 해당 파일을 지우고 재개한다. 분석 대상 본문과 영상 제목은 지시문과 구분된 JSON 데이터로 전달한다. 배치마다 기존 세션, 사용자 설정, MCP 및 도구가 배제된 새 세션을 열고 응답의 ID 순서와 허용값을 검사한다. 과거 Windows 실행은 제한된 파일시스템 프로필을 사용했다. 다른 운영체제는 읽기 전용 CLI 샌드박스를 사용하므로 로컬 자료 접근 제약을 동일하게 재현할 경우 별도의 격리 실행 환경이 필요하다.

## 과거 실행 기록

1. 인간 합의 댓글 750개를 영상 단위 5개 fold로 나누었고 Zero-shot, Random Few-shot, Balanced Few-shot을 각각 실행했다. Few-shot은 학습 fold에서 30개를 선정했고 seed는 `42 + fold`였다. 표준 입력과 배치 20개를 사용했다. 예시 프롬프트에는 5차원 점수만 전달했다.
2. 전체 코퍼스 실행은 인간 합의 750개의 ID 정렬 후 seed 42로 예시 30개를 비복원 추출해 고정했다. 처음 1,040개는 표준 입력에 20개씩, 다음 400개는 표준 입력에 50개씩 실행했다. 나머지 79,474개는 번역문만 담은 compact 입력에 최대 50개씩 실행했다. 과거 CLI 버전은 `0.171.0-alpha.13`이었다.
3. 논문 분석에 사용된 추가 500개의 5차원 점수는 이 전체 코퍼스의 Random Few-shot 예측에서 가져왔다. 대상 500개 중 4개는 표준 입력, 496개는 compact 입력으로 처리되었다. 역사적 배치에는 분석 표본 밖의 댓글도 포함되어 있었다. `--target-csv`로 500개만 다시 실행하면 이 댓글들로 새 배치를 구성한다. 표준 프롬프트를 쓰려면 `--transport standard --batch-size 20`으로 지정한다.
4. `full_predictions.csv`의 AI 평가 열은 당시 5차원 처리와 함께 나온 잠정 출력이다. 별도의 AI 평가 여부·태도 검증과 최종 500개 재분류는 아래 실행기를 사용한다.

로컬 검증에서는 합성 댓글로 예시와 평가 대상 분리, 응답 검증, 출력 저장 및 재개를 점검했다. 또한 논문 표본 500개의 실행 계획과 과거 OOF 프롬프트 120개 해시를 원본 기록과 대조했다. 분류 모델의 새 응답을 비교하려면 현재 계정에서 같은 모델에 접근할 수 있어야 한다.

## AI 평가 여부·태도(U/V)

보존된 U/V 교차검증 입력은 `node labeling/run_uv_codex.js check <입력_폴더>`로 검증한다. Node.js 18 이상을 사용한다. 120개 배치가 보존된 폴더를 지정하면 Zero-shot, Random Few-shot, Balanced Few-shot 대상 총 2,250개를 점검한다. `pilot`은 한 배치, `all`은 모든 배치를 실행한다. 예측은 세 번째 경로 인자에 저장된다. 과거 Windows npm 설치 경로 고정을 제거하고 도구 차단 및 응답 검증을 보강했다.

최종 500개 U/V 재분류 코드는 11월 29일 실행 보고서에 남은 조건을 사용한다. 인간 합의 750개 전체에서 결합 범주 5개당 6개씩 seed 42로 비복원 추출해 고정 예시 30개를 구성한다. 인간 합의 댓글과 겹치지 않는 500개를 20개씩 25개 배치로 만들고, 각 영상의 확인된 AI와 인간 역할 및 미확인 범위를 제공한다. 과거 최종 U/V 분류의 CLI 버전은 `0.172.0`으로 기록되어 있다.

```sh
python labeling/prepare_uv500.py prepare --gold gold_final_750_v1.csv --targets additional_inputs_500.csv --context video_context.csv --out runs/uv500
node labeling/run_uv_codex.js check runs/uv500/blind_inputs
node labeling/run_uv_codex.js pilot runs/uv500/blind_inputs runs/uv500/predictions
node labeling/run_uv_codex.js all runs/uv500/blind_inputs runs/uv500/predictions
python labeling/prepare_uv500.py collect --mapping runs/uv500/row_id_map.csv --predictions runs/uv500/predictions --out runs/uv500_predictions.csv
```

입력 준비에 NumPy가 필요하다. `--gold`에 댓글 본문, 영상, 순위 및 최종 인간 U/V가 포함돼야 한다. `--targets`의 기존 라벨은 가져오지 않는다. `--context`에는 영상별 `video_id`, `AI_scope_recorded`, `human_scope_recorded`, `unknown_or_caveat`가 필요하다. 표본 텍스트, 전체 프롬프트, 예시 ID와 원본 ID 대응표가 포함되는 개별 실행 결과는 로컬에 저장한다.

최종 실행 당시의 예시 순서, 배치 순서, 실제 프롬프트 및 원본 예측 아카이브는 확인된 제출 자료에서 발견되지 않았다. 예시 선택은 보존된 교차검증 준비 코드의 NumPy 추출 방식을 따른다. 분류 지침은 보존된 U/V 교차검증 프롬프트를 사용한다. 따라서 이 경로는 보고서에 명시된 방법의 재구성이다. 배치 무결성 검사와 모의 결과 병합은 로컬에서 통과했으며, 최종 500개의 실제 AI 예측은 새로 생성하지 않았다. 제출본에 포함되는 RQ3 v8·v9 입력과 해당 입력을 사용하는 RQ4 분석은 U/V 확정 재분류 이전의 자료다.
