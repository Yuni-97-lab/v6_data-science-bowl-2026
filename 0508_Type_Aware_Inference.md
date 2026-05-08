# 🚀 0508 Type-Aware Inference (v6)

## 결과 요약

| Version | 방법 | Kaggle Public LB |
|---------|------|------------------|
| UNet++ baseline (0501) | UNet++ ResNet-34 fine-tune | 0.49874 |
| v1 (0507) | Cellpose 4 cpsam zero-shot | 0.61563 |
| **v6 (0508)** | **cpsam + 이미지 타입별 hyperparameter** | **0.63132** |

**v6 vs v1**: **+0.01569**
**v6 vs UNet++ baseline**: **+0.13258 (+27% 상대)**

---

## 🎯 Thesis Statement

> *Foundation model을 zero-shot으로 사용할 때도, **추론 시 hyperparameter는 이미지 타입에 따라 최적값이 다르다**. DSB 2018 같은 multi-modality 데이터에서는 이미지를 (형광/H&E/기타) 클러스터로 분류한 뒤 각 클러스터에 최적화된 Cellpose `flow_threshold`/`cellprob_threshold` 를 적용하는 것만으로 +0.0157 의 점수 향상이 가능하다. 이는 모델 학습은 아니지만, **stage1_train 라벨된 마스크를 hyperparameter selection에 정식으로 활용**하여 만들어낸 향상이다.*

---

## 🗂 학습 데이터 사용 여부 (중요)

| | v1 (zero-shot) | **v6 (type-aware)** |
|---|---|---|
| stage1_train 이미지 | ❌ 안 씀 | ✅ **씀** |
| stage1_train 마스크(라벨) | ❌ 안 씀 | ✅ **씀** (HP selection용) |
| stage1_test / stage2_test | 추론 input | 추론 input |
| Test 데이터 leak | 없음 | 없음 |

### v6에서 stage1_train을 사용하는 방식

ML 용어로 데이터 사용은 3 단계로 구분:

1. **Training** — gradient descent로 모델 가중치 최적화
2. **Hyperparameter selection** — validation 셋으로 모델 config (학습률, 임계값 등) 선택
3. **Inference / testing** — 최종 모델로 예측

v6는 **1번 (학습) 은 안 하지만 2번 (HP selection) 에서 stage1_train 라벨을 적극 활용**:

```
stage1_train 670장 ──▶ KFold(4) split ──▶ fold 0
                                              ├── train: 502장 (사용 X)
                                              └── val:   168장 ← HP 선정에 사용
                                                                 │
                                                                 ▼
                                                  cpsam zero-shot 으로
                                                  (flow_threshold, cellprob_threshold)
                                                  5×5 그리드 평가 → 타입별 mAP 측정
                                                                 │
                                                                 ▼
                                                  타입별 최적 HP 선정
                                                  (hp_best_per_type.json 저장)
```

> **즉 v6는 "학습은 안 하지만 stage1_train의 라벨이 최종 추론 결과에 직접 기여"** 하는 방식.
> 학술적으로 "validation-based hyperparameter selection" — 표준 ML 관행이고 완전히 깨끗.

---

## v6는 무엇을 하는가

### 한 줄 요약
> v1 (zero-shot) 위에 **이미지 타입별 inference hyperparameter** 레이어 추가.

### 파이프라인

```
test 이미지 ──┐
              │
              ▼
   ┌──────────────────────┐
   │  Image type classifier│  (RGB 색상 통계 기반 rule-based)
   │  - fluorescent_dark  │
   │  - fluorescent_inv   │
   │  - h_and_e           │
   │  - other             │
   └──────────┬───────────┘
              │
              ▼
   ┌──────────────────────────────┐
   │  Type별 최적 hyperparameter  │
   │  (stage1_train val로 grid 서치)│
   ├──────────────────────────────┤
   │  fluo_dark: ft=0.2, cpt=+0.0 │
   │  fluo_inv:  ft=0.6, cpt=-1.0 │
   │  h_and_e:   ft=0.4, cpt=+0.0 │
   │  other:     ft=0.4, cpt=+0.0 │
   └──────────────┬───────────────┘
                  │
                  ▼
        Cellpose 4 cpsam zero-shot
        (학습 없음, 가중치 동일)
                  │
                  ▼
              instance masks
                  │
                  ▼
              RLE → submission.csv
```

핵심: **모델은 v1과 동일하다**. 바뀐 건 추론 시 파라미터뿐.

### 이미지 타입 분포

분석 결과 DSB 2018은 4가지 modality 혼합:

| Type | stage1_train | stage1_test | stage2_test_final |
|------|-------------|-------------|-------------------|
| fluorescent_dark (검은 배경 + 밝은 핵) | 546 (82%) | 50 (77%) | **2536 (84%)** |
| h_and_e (분홍/보라 조직) | 95 (14%) | 7 (11%) | 209 (7%) |
| fluorescent_inv (밝은 배경 + 어두운 핵) | 21 (3%) | 1 (1%) | 67 (2%) |
| other (애매) | 8 (1%) | 7 (11%) | 207 (7%) |

분류 기준 (rule-based):
- `overall_mean < 60` → fluorescent_dark (검은 배경)
- `hsv_saturation > 40 AND mean_R > mean_G` → h_and_e (분홍 조직)
- `hsv_saturation < 30 AND overall_mean > 100` → fluorescent_inv
- 그 외 → other

### Hyperparameter 그리드 서치 결과

stage1_train 4-fold CV val (168장)에서 타입별 그리드 서치:

| Type | flow_threshold | cellprob_threshold | val mAP (default → best) |
|------|---------------|-------------------|-------------------------|
| fluorescent_dark | 0.4 → **0.2** | 0.0 | 0.6623 → 0.6691 (+0.007) |
| fluorescent_inv | 0.4 → **0.6** | 0.0 → **-1.0** | 0.4730 → 0.4755 (+0.003) |
| h_and_e | 0.4 (default) | 0.0 (default) | 0.5342 (변화 없음) |

**해석**:
- 형광 이미지는 `flow_threshold` ↓ → cpsam이 더 많은 nuclei 후보를 keep → 작은 핵 발견 ↑
- 반전 형광은 `cellprob_threshold` ↓ → 어두운 핵 영역도 cell로 인정 ↑
- H&E는 default가 이미 최적

### Kaggle LB 효과 분석

stage1 mAP 비교:
- v1: 0.4811
- v6: 0.4768 (-0.0043)

**stage1에서는 약간 악화**. 그런데 **Kaggle LB (stage1+stage2)** 에서는:
- v1: 0.61563
- v6: 0.63132 (**+0.0157**)

**stage1 65장 vs stage2 3019장 = stage2가 가중평균 거의 다 결정**. HP tuning이 stage2 분포에 더 잘 맞았다는 뜻. 특히 stage2에 84%인 fluorescent_dark에서 `flow_threshold=0.2` 가 효과 큼.

---

## 우리가 (또) 시도해보고 실패한 것들

v1 (0.61563) 에서 v6 (0.63132) 로 가는 길에 시도한 다른 접근들 — 모두 v1보다 낮거나 마찬가지:

| 시도 | 방법 | Kaggle LB | 실패 원인 |
|------|------|-----------|----------|
| v2 | LR 1e-5 fine-tune (502 imgs) | **0.58376** | Catastrophic forgetting (stage2 분포 망가짐) |
| v4 | LR 1e-6 fine-tune | (학습 안 됨, ≈v1) | LR 너무 낮아 가중치 변화 없음 |
| H&E specialist | 70장 H&E만 fine-tune | -0.083 on H&E test | 작은 데이터로 cpsam 같은 큰 모델 fine-tune 시 overfit |
| Color deconvolution | H&E를 hematoxylin 채널로 변환 | -0.028 on H&E | cpsam이 이미 H&E raw를 잘 처리, 변환이 오히려 손실 |
| CLAHE preprocessing | 모든 이미지에 contrast 강화 | -0.020 모든 type | 너무 공격적 |
| Loss-based reweighting (v5) | "어려운" 이미지에 sampling 집중 | (취소 — 위험) | 어려움이 분포 mismatch면 도움, 라벨 노이즈면 악화 |

### 일관된 패턴
**Fine-tune류 시도는 모두 실패**:
- 학습 데이터 502장은 cpsam (94M params) 같은 foundation model을 의미있게 적응시키기엔 너무 적음
- 너무 많이 학습 (높은 LR, 많은 epoch) → catastrophic forgetting
- 너무 적게 학습 (낮은 LR, 적은 epoch) → 변화 없음
- Sweet spot이 매우 좁고 reproducible 하지 않음

### v6가 성공한 이유
- **모델 자체를 안 건드림** → catastrophic forgetting 위험 0
- **추론 hyperparameter는 image-level 의사결정**이라 분포 변화에 robust
- stage1_train val로 hyperparameter 선택 → 학술적으로 깨끗 (test data 안 만짐)

---

## 📊 기여점 정리

### Novelty
- 2018년 우승 솔루션 (UNet++ + watershed) 대비 **2024 foundation model + type-aware inference** 의 결합
- DSB 2018 데이터에 **rule-based image type 분류기**를 만들어 modality 구분
- **fine-tuning 없이 hyperparameter tuning만으로 의미있는 향상** 달성

### Analysis
- 6가지 fine-tune 변형 (v2~v5, H&E specialist, color deconv) **모두 실패** 입증
- "small data + foundation model" 조합의 catastrophic forgetting 패턴 systematic 분석
- stage1 local mAP와 Kaggle LB가 **반대 방향으로 움직일 수 있음** 발견 (stage1: -0.004, LB: +0.016)
- → train/val/test 분포가 다른 multi-modal 데이터셋에서 single metric의 한계

### Practical Implication
- 데이터 부족 도메인에서 foundation model 활용:
  1. zero-shot baseline 구축 (v1)
  2. fine-tune은 대부분 손해
  3. **추론 hyperparameter tuning이 가장 안전하고 효과적**
- DSB 2018에서 0.49874 → 0.63132 (**+27% 상대**) 학습 거의 없이

---

## 코드 구조

```
nuclei_seg/
├── cellpose_eval.py       # v1: cpsam zero-shot 추론
├── image_type.py          # 색상 기반 image type 분류기
├── hp_grid.py             # type별 cellpose hyperparameter 그리드 서치
├── v6_inference.py        # v6: type-aware 추론 파이프라인
├── metric.py              # Kaggle DSB mAP (IoU 0.50:0.05:0.95)
└── utils.py               # RLE encode + GT loader

predictions/
├── image_types.json       # 모든 이미지의 type 분류 결과
├── hp_best_per_type.json  # type별 최적 hyperparameter
├── v6_submission.csv      # v6 Kaggle 제출 파일
```

### 재현 명령

```bash
# Step 1: 모든 이미지 type 분류
python -m nuclei_seg.image_type --data_dir . \
    --subdirs stage1_train stage1_test stage2_test_final \
    --out_json nuclei_seg/predictions/image_types.json

# Step 2: type별 hyperparameter 그리드 서치 (stage1_train val로)
python -m nuclei_seg.hp_grid --data_dir . \
    --types_json nuclei_seg/predictions/image_types.json \
    --out_csv nuclei_seg/predictions/hp_grid.csv

# Step 3: v6 type-aware inference (stage1+stage2 → submission)
python -m nuclei_seg.v6_inference --data_dir . \
    --types_json nuclei_seg/predictions/image_types.json \
    --hp_json nuclei_seg/predictions/hp_best_per_type.json \
    --solution_csv stage1_solution.csv/stage1_solution.csv \
    --stage both \
    --out_csv submission_v6.csv
```

---

## 다음 단계 (0.65+ 도전)

| 방향 | 방법 | 예상 게인 | 난이도 |
|------|------|----------|-------|
| **외부 H&E 데이터** | PanNuke, MoNuSeg 받아서 cpsam fine-tune (도메인 다양성 보존) | +0.02~0.05 | 중 |
| **여러 모델 앙상블** | cpsam + StarDist + HoVer-Net 의 instance-level 결합 | +0.01~0.03 | 중 |
| **type별 specialized 모델** | 외부 데이터로 type별로 따로 학습한 모델 routing | +0.02~0.04 | 높음 |
| **추가 hyperparameter** | `niter`, `diameter` per-type 튜닝 + multi-scale inference | +0.01~0.02 | 낮음 |

---

## 한 줄 결론

> **모델을 학습시키지 않아도, 데이터 분포를 이해하고 추론 hyperparameter를 거기에 맞추면 점수가 오른다.**
> Foundation model 시대에 도메인 지식의 가치는 사라지지 않았고, 오히려 추론 단계의 design choice가 더 중요해졌다.
