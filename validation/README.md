# 기존 OOF 예측 검증

이 명령은 저장된 결과를 읽어 논문 지표를 계산한다. Codex CLI나 API 키 없이 실행할 수 있다.

## 수용 5차원

`--predictions-root` 아래에 `zero_shot`, `random_few_shot`, `balanced_few_shot` 폴더를 두고 각 조건의 `oof_predictions.csv`를 넣는다. 골드에는 댓글 ID와 다섯 점수가 필요하며 메타데이터에는 `comment_id,category,video_id`가 필요하다.

```sh
python validation/evaluate_acceptance_oof.py --gold-labels data/local/gold_labels_750.csv --metadata data/local/gold_inputs_750.csv --predictions-root data/local/acceptance_oof --output runs/acceptance_oof_summary.json
```

750개 댓글과 다섯 수용 차원의 3,750쌍을 합친 뒤 0, 1–2, 3, 4–5의 네 범주 F1을 동일 가중 평균한다. 통합 Macro-F1은 Zero-shot 0.5986, Random Few-shot 0.6199, Balanced Few-shot 0.6186이다. 과거 예측에서 다시 계산한 전체 집계는 [검증 수치](acceptance_oof_validation.json)를 참고한다.

## AI 활용 평가 여부와 태도

Drive의 `UV_5fold_교차검증_결과및재현자료.zip`과 내부의 `UV_predictions.zip`을 풀어 로컬에서 준비한다. `--data`는 `gold_labels.csv`, `current_labels_1250.csv`, `manifest.json`이 있는 평가 전용 폴더다. `--predictions` 아래에는 `<method>/fold_N/batch_XX/predictions.json` 폴더 구조를 유지한다.

```sh
python validation/uv/evaluate_uv.py --data data/local/uv_oof/evaluation --predictions data/local/uv_oof/predictions --out runs/uv_oof_metrics
```

각 조건에서 평가 대상 750개의 ID와 U/V 허용 조합을 확인한다. Balanced Few-shot은 U Macro-F1 0.756395, V 전체 Macro-F1 0.722169였다. V 전체에는 해당 없음 범주가 포함된다.

합성 데이터로 OOF 입력 준비와 배치 구조를 점검하려면 루트 README의 합성 예제 생성 후 아래 명령을 실행한다.

```sh
python validation/uv/prepare_uv.py --source-csv runs/fixture/data/input_1250.csv --context runs/fixture/data/video_context.csv --folds runs/fixture/data/fold_assignments.csv --out runs/uv_oof_fixture
node labeling/run_uv_codex.js check runs/uv_oof_fixture/blind_inputs
```

`blind_inputs`와 정답이 있는 `evaluation`은 별개다. 실행을 재개하려는 경우에만 [라벨링 안내](../labeling/README.md)의 CLI 명령을 참고한다.
