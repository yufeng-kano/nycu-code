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
- SigLIP 2 的 tokenizer 要用 `transformers.Siglip2Tokenizer`，補到 64 個 token。transformers 5.2.0 的 `AutoTokenizer` 和 `AutoProcessor` 讀這個模型會出錯。

## 資料

- 資料放 `data/`，輸出放 `outputs/`，兩個都在 `.gitignore` 裡。
- `scripts/download_imagenette.sh` 呼叫官方的 `src.tools.download_data`，把 ImageNette 下載到 `data/imagenette2/`。
- `scripts/download_distilled_imagenette.sh` 把官方釋出的蒸餾影像下載到 `data/distilled/<tag>/`。重現用的是 `imagenette_dinov3_noise_ipc10`，對應論文 Table B.4 的 56.4 ± 0.8。
- 論文說的 real 初始化，在官方程式裡是 `--init rded`。
