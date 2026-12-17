# 官方程式碼與環境

## 官方程式碼

- 來源是 `GeorgeCazenavette/drifting-distillation`，固定在 commit `9615f037562c2ea57cf163381d7103bd01a778a2`。
- `scripts/fetch_upstream.sh` 把它 clone 到 `src/drifting-distillation/`。這個資料夾在 `.gitignore` 裡，不進本 repo。
- 不進本 repo 的原因：官方 README 寫明 `train_dc.py`、`dc_utils.py`、`edc_utils.py` 的上游沒有授權聲明，而本 repo 是公開的。
- 官方檔案一行不改。`git -C src/drifting-distillation status` 必須是乾淨的。
- 自己的程式放在 `src/dermadrift/`，用參數或自己的進入點接上官方函式。接不上才 monkey patch（見 [distillation.md](distillation.md)）。
- 官方套件的 import 名稱是 `src`。自己的套件叫 `dermadrift`，不能叫 `src`。

## 環境

- 用 uv，Python 3.14。
- 套件版本照官方 `requirements.txt` 的固定版本，記在 `pyproject.toml` 和 `uv.lock`。
- 官方 README 用 conda 裝 libarchive，那只用來解 HMDB51 影片資料集的壓縮檔，這個專案用不到。
- 執行方式見 [layout.md](layout.md)：一律用 `scripts/run.sh <module>`。

## 權重

- encoder 的權重在第一次使用時從 Hugging Face 下載到快取。`scripts/download_weights.sh` 可以先把會用到的權重都抓好。
- DINOv3 要先在 Hugging Face 的模型頁同意授權。本機的 `.env` 裡有 `HF_TOKEN`，`scripts/run.sh` 會自動讀它。
- Colab 不用 token：DINOv3 的權重由 script 從本機快取傳過去。nptu 只跑不需要授權的 encoder（CLIP、SigLIP 2、MoCo-v3）。
- MoCo-v3 的權重是 `nyu-visionx/moco-v3-vit-b`（ViT-B/16，commit `7d091cd`），不用申請就能下載。這個 Hugging Face repo 沒有寫授權，README 只有自動產生的範本。論文附錄 F 只寫權重從這個 repo 載入，以及 MoCo-v3 官方釋出的版本是 CC BY-NC 4.0（官方 repo `facebookresearch/moco-v3` 的 LICENSE 也是 CC BY-NC 4.0）。這份 Hugging Face 權重本身的授權無法確定，照官方版本當成只能非商業使用。DermaMNIST 也是 CC BY-NC 4.0，這個專案是課程作業，不衝突。官方程式裡的 `_moco_vit.py` 是 MIT，那只涵蓋模型程式碼，不涵蓋權重。
- SigLIP 2 的 tokenizer 要用 `transformers.Siglip2Tokenizer`，補到 64 個 token。transformers 5.2.0 的 `AutoTokenizer` 和 `AutoProcessor` 讀這個模型會出錯。

## 資料

- 資料放 `data/`，輸出放 `outputs/`，兩個都在 `.gitignore` 裡。
- `scripts/download_imagenette.sh` 呼叫官方的 `src.tools.download_data`，把 ImageNette 下載到 `data/imagenette2/`。
- `scripts/download_distilled_imagenette.sh` 把官方釋出的蒸餾影像下載到 `data/distilled/<tag>/`。重現用的是 `imagenette_dinov3_noise_ipc10`，對應論文 Table B.4 的 56.4 ± 0.8。
- 論文說的 real 初始化，在官方程式裡是 `--init rded`。

## EmbeddingGemma 2 的環境

`google/embeddinggemma-2`（Apache 2.0，不用申請）需要 transformers 5.18 以上。主環境固定在 transformers 5.2.0，不升級：`scripts/run.sh` 每次執行都會同步環境，升級會讓排隊中的實驗和其他機器在中途換版本。

EmbeddingGemma 2 用獨立的 uv 專案 `envs/eg2/`，有自己的 `pyproject.toml`、`uv.lock` 和 `.venv`，由 `scripts/run_eg2.sh <module>` 執行。主環境的 `pyproject.toml`、`uv.lock`、`.venv` 不因為它而改動。

`scripts/run_eg2.sh` 和 `scripts/run.sh` 一樣：工作目錄是專案根目錄，`PYTHONPATH` 相同，會讀 `.env`。差別只在用 `uv run --project envs/eg2`。

和主環境不同的套件（兩個 `uv.lock` 逐一比對）：

| 套件 | 主環境 | `envs/eg2` |
|---|---|---|
| transformers | 5.2.0 | 5.24.1 |
| huggingface-hub | 1.4.1 | 1.33.0 |
| tokenizers | 0.22.2 | 0.23.3 |
| sentence-transformers | 無 | 6.3.0 |

其他套件版本全部相同，包括 torch 2.10.0、torchvision 0.25.0、timm 0.9.8。

- transformers 停在 5.24.1：5.18 以上要 huggingface-hub 1.31 以上，5.25 起要 2.4 以上，而 `gradio==6.6.0` 要 huggingface-hub 低於 2.0。5.24.1 是同時滿足兩邊的最後一版。
- 模型卡要求 sentence-transformers 6.1.0 以上。
- 官方程式在這個環境照常執行：MoCo-v3、DINOv3、SigLIP 2、CLIP 的 extractor 在 CPU 上用 `cls_grid` 跑同一批隨機輸入，兩個環境的輸出完全相同（最大差 0）。只量了 CPU forward，沒有量 GPU 和蒸餾。
- 兩個環境共用 Hugging Face 快取 `~/.cache/huggingface/hub`。新版 huggingface-hub 寫進快取後，主環境照常讀得到權重。

權重由 `scripts/download_eg2_weights.sh` 下載到快取（1.4 GB，不用 token）。檔案只有一個 `model.safetensors`，裡面有文字、影像、聲音三部分。載入時用 `config_kwargs={"audio_config": None}` 跳過聲音部分，剩 4.39 億參數，用 float32。
