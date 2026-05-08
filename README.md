# DSB 2018 Nuclei Segmentation — Type-Aware Inference (v6)

[Kaggle Data Science Bowl 2018](https://www.kaggle.com/competitions/data-science-bowl-2018) 에 Cellpose 4 (cpsam) zero-shot + 이미지 타입별 hyperparameter tuning 으로 접근.

## 결과

| Method | Kaggle Public LB |
|--------|------------------|
| UNet++ ResNet-34 baseline (직접 학습) | 0.49874 |
| v1: Cellpose 4 cpsam zero-shot | 0.61563 |
| **v6: cpsam + per-type hyperparameter** | **0.63132** |

v1 → v6: **+0.01569**
UNet++ → v6: **+0.13258 (+27% 상대)**

자세한 분석은 [0508_Type_Aware_Inference.md](./0508_Type_Aware_Inference.md) 참고.

## v6 동작 방식

1. **이미지 type 분류** — 각 test 이미지를 색상 통계로 4 타입 중 하나로 분류 (rule-based)
   - `fluorescent_dark`: 검은 배경 + 밝은 핵 (대부분)
   - `fluorescent_inv`: 밝은 배경 + 어두운 핵 (반전)
   - `h_and_e`: 분홍/보라 조직 (H&E 염색)
   - `other`: 기타

2. **타입별 최적 hyperparameter 적용** — `stage1_train` 4-fold val 셋에서 그리드 서치로 미리 선정
   - `flow_threshold`: 핵 후보 필터링 강도
   - `cellprob_threshold`: 픽셀이 cell 인지 결정하는 임계값

3. **Cellpose 4 cpsam zero-shot 추론** — 모델 자체는 학습 X, 입력 이미지도 변형 X.
   타입별 다른 hyperparameter만 적용해서 instance mask 생성.

> 모델 학습은 **하지 않음**. 단, `stage1_train` 라벨된 마스크는 **hyperparameter selection**
> 단계에서 정식으로 사용됨 (validation-based model selection — 표준 ML 관행).

## 구성

```
.
├── 0508_Type_Aware_Inference.md   # 실험 보고서
├── README.md
├── requirements.txt
└── nuclei_seg/
    ├── cellpose_eval.py           # cpsam zero-shot 추론 (v1 reference)
    ├── image_type.py              # rule-based 이미지 type 분류기
    ├── hp_grid.py                 # 타입별 hyperparameter 그리드 서치
    ├── v6_inference.py            # v6 메인: type-aware 추론
    ├── metric.py                  # Kaggle DSB mAP (IoU 0.50:0.05:0.95)
    ├── utils.py                   # RLE encode + GT loader
    └── predictions/
        ├── image_types.json       # 모든 이미지의 type 분류 결과 (precomputed)
        ├── hp_best_per_type.json  # 타입별 최적 hyperparameter (precomputed)
        ├── hp_grid.csv            # 그리드 서치 raw 결과
        └── v6_per_image.csv       # v6 stage1_test per-image mAP
```

## 환경

Python 3.9+, RTX 3080 (CUDA 12.4) 에서 검증.

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## 데이터

[Kaggle DSB 2018 Data 페이지](https://www.kaggle.com/competitions/data-science-bowl-2018/data) 에서:

- `stage1_train.zip` → `stage1_train/` (HP 그리드 서치용 — 라벨 사용)
- `stage1_test.zip` → `stage1_test/` (추론 input)
- `stage1_solution.csv.zip` → `stage1_solution.csv/` (local 평가용)
- `stage2_test_final.zip` → `stage2_test_final/` (추론 input)

## 재현 명령

### v6 전체 파이프라인 (zero → submission)

```bash
# Step 1: 모든 이미지 type 분류 (재현 가능, image_types.json 생성)
python -m nuclei_seg.image_type \
    --data_dir . \
    --subdirs stage1_train stage1_test stage2_test_final \
    --out_json nuclei_seg/predictions/image_types.json

# Step 2: 타입별 hyperparameter 그리드 서치 (stage1_train val 사용)
python -m nuclei_seg.hp_grid \
    --data_dir . \
    --types_json nuclei_seg/predictions/image_types.json \
    --out_csv nuclei_seg/predictions/hp_grid.csv

# Step 3: v6 type-aware inference (stage1+stage2 → submission CSV)
python -m nuclei_seg.v6_inference \
    --data_dir . \
    --types_json nuclei_seg/predictions/image_types.json \
    --hp_json nuclei_seg/predictions/hp_best_per_type.json \
    --solution_csv stage1_solution.csv/stage1_solution.csv \
    --stage both \
    --out_csv submission_v6.csv
```

### v1 (zero-shot 베이스라인) 재현

```bash
python -m nuclei_seg.cellpose_eval \
    --data_dir . \
    --solution_csv stage1_solution.csv/stage1_solution.csv \
    --stage both \
    --out_csv submission_v1.csv
```

## 평가 지표

Kaggle DSB 2018 공식 metric: IoU threshold 0.50 부터 0.05 간격으로 0.95 까지의 average precision 평균.
구현은 [`nuclei_seg/metric.py`](nuclei_seg/metric.py).

## 외부 라이브러리

- [Cellpose](https://www.cellpose.org/) (`pip install cellpose>=4.0`) — Stringer & Pachitariu, 핵심 추론 엔진
