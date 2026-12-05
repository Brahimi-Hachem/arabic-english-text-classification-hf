# Data

Raw data is git-ignored. Do not commit it.

## Source
- Dataset: `asas-ai/Arabic_Sentiment_Twitter_Corpus` on the Hugging Face Hub (https://huggingface.co/datasets/asas-ai/Arabic_Sentiment_Twitter_Corpus)
- Pinned revision: `36a4fddbeb19029993871bc286e89e0296f2e558`
- Licence on the dataset card: CDLA-Sharing-1.0 (checked 2026-12-05). The card credits Kaggle (mksaad) as the origin.
- Downloaded: 2026-12-05 with `python data/download.py`. No account or token needed.
- Files that land in `data/raw/`:
  - `train-00000-of-00001-be509c50eead48d9.parquet` (45,275 rows), sha256 `8964979e966ab361a5d2cc2bf14aaecc2f0c5afd3ba9c46ca30497d58ed8bfc7`
  - `test-00000-of-00001-3b8479288762201e.parquet` (11,520 rows), sha256 `af339ec8cc9a0f3d2f87bfa4c518db2756e379eaf52d86e4a9a126835a29182f`
  - `README.md` (dataset card), sha256 `aad1f6430adf6f5c983d46443f6cdd85dc9a5e994353a36c53c59aeee294b267`
- Columns: `label` (`pos` / `neg`, no neutral class), `tweet` (text).

## Processing (derived, git-ignored)
- `data/processed/` holds test-set predictions with tweet text. Git-ignored.
- The corpus is not redistributed in this repo. Anyone who wants to rerun it downloads it with the script.
