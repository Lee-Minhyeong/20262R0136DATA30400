# 20262R0136DATA30400
Korea University / DATA304 / Big Data Analysis / Final Project: *Which Product Are These Reviews About?*

Final submission: `2022320078_final.csv`, Kaggle public Recall@10 **0.79715**.

## Reproduce the final submission

1. Put the provided data in the repository root: `catalog.json`, `train_gold.json`, `test_queries.json`, `category_taxonomy.txt`.
2. Download [`artifacts.zip`](https://drive.google.com/file/d/1vHHixMsrOeDk8GUESle8Gzr48Q8YT9sv/view?usp=sharing) (153 MB) from Google Drive and unzip it into `artifacts/`, so that `artifacts/*.jsonl` exists:

```bash
pip install gdown
gdown 1vHHixMsrOeDk8GUESle8Gzr48Q8YT9sv -O artifacts.zip
unzip artifacts.zip -d artifacts
```
3. Run

```bash
bash run.sh
```

This uses only the CPU (about 2-3 hours on 4 cores) and writes `2022320078_final.csv`, byte-identical to the submitted file.
`artifacts/` holds the first-stage rankings and cross-encoder scores produced by the trained models (18 files, listed below).
To regenerate them from trained checkpoints instead, train the checkpoints with the commands below (placed in `checkpoints/` with the names used in `run.sh`) and run `bash run.sh --full` on a CUDA GPU (about 15 hours on one NVIDIA L4, or about 8 hours on an A100).

All random seeds are fixed to 42 (`random`, `numpy`, `torch`, `torch.cuda`); LightGBM runs with `deterministic=True` and fixed seeds.

## Pipeline

```
5 reviews ──┬─ BERT-IDF dense (hard-negative trained) ─┐
            ├─ BM25 ──────────────────────────────────┴─ weighted RRF (k=15, 1.75:1) → top-200 candidates
            │                                                       │
            │          ELECTRA-base cross-encoder scores (4 training stages) + ELECTRA-large scores (epochs 1, 2 and 4)
            │                                                       │
            │                    LambdaMART × 7 (23 lexical/dense/category features + 3 CE features)
            │                                                       │
            └─ review-to-review "twin" search over the 20,000 training instances (TF-IDF, hubness-corrected)
                                                                    │
      weighted RRF: large LambdaMART epochs 1, 2, 4 (0.35 each) + base LambdaMART 1:1:2:2 (sum 0.3) + hn2 dense 0.2 + twins 0.5 (2.5 if sim ≥ 0.396)
                                                                    │
                                                            top-10 product IDs
```

| Step | Script | Notes |
|---|---|---|
| Dense retrieval | `evaluate_idf_hybrid.py`, `ltr_rerank/train_dense_hn.py` | `bert-base-uncased` bi-encoder, IDF-weighted pooling over the five reviews, then 2 epochs of hard-negative training |
| BM25 | `evaluate_idf_hybrid.py` | over title, store, features, description |
| Cross-encoder | `ltr_rerank/train_cross_encoder_v2.py` | `google/electra-base-discriminator`, listwise softmax over 1 positive + 15 hard negatives; 4 epochs in total, the last two on negatives mined with the hard-negative dense model. `google/electra-large-discriminator`, 4 epochs on the same negatives (lr 5e-6, 5e-6, 3e-6, 2e-6; 2 queries per step); the checkpoints after epochs 1, 2 and 4 are used |
| LambdaMART | `ltr_rerank/ltr_features.py`, `ltr_rerank/final_submission.py` | trained on the 2,000 held-out queries; 7 leaves, 150 rounds, mean of 5 seeds |
| Twin matching | `ltr_rerank/final_submission.py` | word + char TF-IDF cosine to training instances; minus the mean top-10 similarity of each training instance to the other training instances (computed on training data only) |

## Training the checkpoints (optional, GPU)

```bash
# Dense bi-encoder with hard negatives (start: BERT-IDF checkpoint)
python ltr_rerank/train_dense_hn.py --encoder-checkpoint checkpoints/bert_idf_epoch_5 --output-dir outputs/dense_hn
# Cross-encoder: mine negatives, train, continue
python ltr_rerank/train_cross_encoder_v2.py mine  --data-dir . --output-dir outputs/ce_v2 --encoder-checkpoint checkpoints/bert_idf_epoch_5
python ltr_rerank/train_cross_encoder_v2.py train --data-dir . --output-dir outputs/ce_v2 --epochs 1
python ltr_rerank/train_cross_encoder_v2.py train --data-dir . --output-dir outputs/ce_v2 --base-model outputs/ce_v2/ce_v2_epoch_1 --run-name ce_v2_cont --epochs 1   # default lr 2e-5
python ltr_rerank/train_cross_encoder_v2.py mine  --data-dir . --output-dir outputs/ce_v3 --encoder-checkpoint outputs/dense_hn/hn_epoch_2
python ltr_rerank/train_cross_encoder_v2.py train --data-dir . --output-dir outputs/ce_v3 --base-model outputs/ce_v2/ce_v2_cont_epoch_1 --run-name ce_v3 --epochs 1 --lr 1e-5
python ltr_rerank/train_cross_encoder_v2.py train --data-dir . --output-dir outputs/ce_v3 --base-model outputs/ce_v3/ce_v3_epoch_1 --run-name ce_v4 --epochs 1 --lr 1e-5
python ltr_rerank/train_cross_encoder_v2.py train --data-dir . --output-dir outputs/ce_v3 --base-model google/electra-large-discriminator --run-name large_v2 --epochs 1 --queries-per-step 2 --lr 5e-6   # A100; lr 1e-5 did not converge
python ltr_rerank/train_cross_encoder_v2.py train --data-dir . --output-dir outputs/ce_v3 --base-model outputs/ce_v3/large_v2_epoch_1 --run-name large_v3 --epochs 1 --queries-per-step 2 --lr 5e-6   # epoch 2
python ltr_rerank/train_cross_encoder_v2.py train --data-dir . --output-dir outputs/ce_v3 --base-model outputs/ce_v3/large_v3_epoch_1 --run-name large_v4 --epochs 1 --queries-per-step 2 --lr 3e-6   # epoch 3 (not used in the final fusion)
python ltr_rerank/train_cross_encoder_v2.py train --data-dir . --output-dir outputs/ce_v3 --base-model outputs/ce_v3/large_v4_epoch_1 --run-name large_v5 --epochs 1 --queries-per-step 2 --lr 2e-6   # epoch 4
```
BERT-IDF bi-encoder (starting point of all dense models), trained before the commands above:
```
python train_bert_ltr.py --epochs 2            # bert-base-uncased, listwise LTR -> ltr_checkpoints/concat_2epoch/epoch_2
python evaluate_idf_hybrid.py train       --encoder bert   # IDF-weighted review pooling, 1 epoch -> bert_idf_checkpoints/epoch_1
python evaluate_idf_hybrid.py train-early --encoder bert   # early stopping on validation R@10; best = early_stop/additional_epoch_5 (R@10 0.484)
```

## Artifacts

| File | Produced by |
|---|---|
| `test_dense_top200.jsonl`, `test_bm25_top200.jsonl` | BERT-IDF dense / BM25, test |
| `val_hn2_dense_top200.jsonl`, `test_hn2_dense_top200.jsonl` | hard-negative dense (`hn_epoch_2`) |
| `val_ce_scores.jsonl`, `test_ce_scores.jsonl` | CE `ce_v2_epoch_1`, old candidates, top-100 |
| `val_ce200_hn2.jsonl`, `test_ce200_hn2.jsonl` | CE `ce_v2_cont_epoch_1`, new candidates, top-200 |
| `val_ce200_v3.jsonl`, `test_ce200_v3.jsonl` | CE `ce_v3_epoch_1` |
| `val_ce200_v4.jsonl`, `test_ce200_v4.jsonl` | CE `ce_v4_epoch_1` |
| `val_ce200_large1.jsonl`, `test_ce200_large1.jsonl` | CE `large_v2_epoch_1` (ELECTRA-large, epoch 1) |
| `val_ce200_large2.jsonl`, `test_ce200_large2.jsonl` | CE `large_v3_epoch_1` (ELECTRA-large, epoch 2) |
| `val_ce200_large3.jsonl`, `test_ce200_large3.jsonl` | CE `large_v5_epoch_1` (ELECTRA-large, epoch 4) |

Validation BM25/dense rankings for the old candidates are in `validation_outputs/bert_idf_best/`.

## Compliance

- Only the provided files are used. Test reviews are used only as unlabeled text (TF-IDF vocabulary), as the assignment allows.
- Pretrained models: `bert-base-uncased`, `google/electra-base-discriminator` and `google/electra-large-discriminator`, general-domain checkpoints not fine-tuned on Amazon product data.
- No external LLM API calls.

## Environment

Python 3.10, PyTorch with CUDA, transformers, LightGBM, scikit-learn (`requirements.txt`). GPU steps were run on AWS SageMaker ml.g6.2xlarge (NVIDIA L4 24GB); ELECTRA-large on Google Colab (NVIDIA A100).
