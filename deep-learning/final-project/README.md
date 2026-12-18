# Dataset Distillation via Drifting on DermaMNIST

這個專案把 Dataset Distillation via Drifting（arXiv 2611.16642）用在皮膚病灶影像資料集 DermaMNIST 上。它比較不同預訓練 encoder 蒸餾出的影像，以及加上文字項的效果，文字項用 EmbeddingGemma 2 或 SigLIP 2 計算。報告原始檔是 `report/main.tex`，簡報原始檔在 `slides/src/project/`。

## 需要什麼

- **系統**：Linux，有 `git`、`uv` 和 `flock`（`scripts/gpu.sh` 用它讓 GPU 工作排隊）。
- **GPU**：NVIDIA，24 GB 記憶體。最大類別 nv 加上 EmbeddingGemma 2 文字項時，要 24 GB 才放得下。
- **Hugging Face token**：DINOv3 的權重要先在 Hugging Face 模型頁同意授權。
- **Anthropic API key**：只有重新產生影像描述時需要。
- **報告**：XeLaTeX，以及 PingFang TC、SF Pro 字型。
- **Key 放哪裡**：專案根目錄的 `.env`（不進 git），寫成 `HF_TOKEN=...` 和 `ANTHROPIC_API_KEY=...`。`scripts/run.sh` 和 `scripts/run_eg2.sh` 會自動讀它。

## 重現步驟

所有指令都在專案根目錄執行。用到 GPU 的指令外面包 `scripts/gpu.sh`，一次只跑一個 GPU 工作。

1. 建環境、下載權重。第一行先呼叫 `scripts/fetch_upstream.sh`，把官方程式碼抓到 `src/drifting-distillation/`，再依 `uv.lock` 裝好 `.venv`。第二行抓 DINOv3、SigLIP 2、CLIP、MoCo-v3 的權重。第三行抓 EmbeddingGemma 2，它用另一個環境 `envs/eg2/`。
```
scripts/setup_env.sh
scripts/download_weights.sh
scripts/download_eg2_weights.sh
```

2. 準備 DermaMNIST：下載官方 npz，轉成 `data/dermamnist/{train,val,test}/`，一類一個資料夾，並檢查張數。
```
scripts/prepare_dermamnist.sh
```

3. 蒸餾一組基準（MoCo-v3），輸出 `outputs/dermamnist/mocov3_noise_ipc10/`，7 類各 10 張。設定檔可以疊加，後面的檔案和命令列參數優先。換 encoder 就把第二個設定檔換成 `dermamnist_siglip2.args` 或 `dermamnist_clip.args`；DINOv3 只給 `dermamnist_dinov3.args`。第二行是換蒸餾 seed：要同時給新的 `--out_dir`，因為輸出資料夾裡已完成的類別會被跳過。
```
scripts/gpu.sh scripts/run.sh dermadrift.distill --config configs/dermamnist_dinov3.args configs/dermamnist_mocov3.args
scripts/gpu.sh scripts/run.sh dermadrift.distill --config configs/dermamnist_dinov3.args configs/dermamnist_mocov3.args --seed 100 --out_dir outputs/dermamnist/mocov3_noise_ipc10_seed100
```

4. 評估：用蒸餾影像從頭訓練分類器，5 個訓練 seed，結果寫到 `outputs/eval/dermamnist/<run>/`。後三行是對照：每類隨機挑 10 張真實影像（`--seed` 用 0、1、2 各挑一組），以及全部訓練資料。
```
scripts/gpu.sh scripts/run.sh dermadrift.evaluate --train_dir outputs/dermamnist/mocov3_noise_ipc10 --name dermamnist/mocov3_noise_ipc10 --seeds 42 43 44 45 46
scripts/run.sh dermadrift.select_random --seed 0 --out_dir outputs/dermamnist/random_ipc10_s0
scripts/gpu.sh scripts/run.sh dermadrift.evaluate --train_dir outputs/dermamnist/random_ipc10_s0 --name dermamnist/random_ipc10_s0 --seeds 42 43 44 45 46
scripts/gpu.sh scripts/run.sh dermadrift.evaluate --train_dir data/dermamnist/train --name dermamnist/full --seeds 42 43 44 --epochs 300
```

5. 文字和文字特徵。`data/` 不進 git，所以描述要重新產生。第一行用 Claude API 為 7,007 張訓練影像各寫一段描述，產生 `data/text/descriptions.jsonl`，文字不會和原本逐字相同。後三行分別產生 `descriptions.pt`（SigLIP 2）、`class_bank.pt`（每類 4 句的類別文字庫，不需要 API）、`descriptions_eg2.pt`（EmbeddingGemma 2）。
```
scripts/run.sh dermadrift.describe --out data/text/descriptions.jsonl --batch
scripts/run.sh dermadrift.text_features --input data/text/descriptions.jsonl
scripts/run.sh dermadrift.text_features --class_bank
scripts/run_eg2.sh dermadrift.text_features --backbone embeddinggemma2 --input data/text/descriptions.jsonl
```

6. 文字項蒸餾：drifting 用 MoCo-v3，文字項用 SigLIP 2（主環境）或 EmbeddingGemma 2（`envs/eg2`）。EmbeddingGemma 2 的類別 5（nv）要另外加 `--text_chunk_views 5` 才放得進 24 GB。
```
scripts/gpu.sh scripts/run.sh dermadrift.distill --config configs/dermamnist_dinov3.args configs/dermamnist_mocov3.args configs/dermamnist_mocov3_text_siglip2_desc.args
scripts/gpu.sh scripts/run_eg2.sh dermadrift.distill --config configs/dermamnist_dinov3.args configs/dermamnist_mocov3.args configs/dermamnist_mocov3_text_eg2_desc.args --classes 0 1 2 3 4 6
scripts/gpu.sh scripts/run_eg2.sh dermadrift.distill --config configs/dermamnist_dinov3.args configs/dermamnist_mocov3.args configs/dermamnist_mocov3_text_eg2_desc.args --classes 5 --text_chunk_views 5
```

SigLIP 2 那組的變體是在同一行指令後面加參數，並給新的 `--out_dir`。每一組都照第 4 步評估，全部實驗和參數見 `docs/plan.md` 的實驗表。
- **權重遞減**：`--text_decay_steps 10000 --out_dir outputs/dermamnist/mocov3_text_siglip2_desc_decay`
- **類別文字庫**：`--text_features data/text/class_bank.pt --out_dir outputs/dermamnist/mocov3_text_siglip2_bank`
- **換蒸餾 seed**：`--seed 100`，`--out_dir` 是原本的名稱加 `_seed100`

7. ImageNette 重現，報告的 ImageNette 表用到它。前兩行下載 ImageNette 和作者釋出的蒸餾影像，第三行自己蒸餾，最後兩行用官方評估各跑 3 個 seed。
```
scripts/download_imagenette.sh
scripts/download_distilled_imagenette.sh
scripts/gpu.sh scripts/run.sh dermadrift.distill --config configs/imagenette_dinov3.args
scripts/eval_imagenette.sh data/distilled/imagenette_dinov3_noise_ipc10 official_dinov3_noise_ipc10
scripts/eval_imagenette.sh outputs/imagenette/dinov3_noise_ipc10 own_dinov3_noise_ipc10
```

8. 報告：第一行從結果檔產生 `report/figures/` 的圖和 `report/tables/` 的表，不用 GPU。第二行在 `report/` 裡編三次 XeLaTeX，得到 `report/main.pdf`。特徵分析的表需要 `outputs/analysis/` 的結果，指令寫在 `src/dermadrift/text_probe.py` 開頭。`main.tex` 開頭的 `\fontdir` 指向等寬字型 `SFNSMono.ttf` 所在的資料夾，要改成自己的路徑。
```
CUDA_VISIBLE_DEVICES= uv run --no-sync --with matplotlib python report/make_figures.py
(cd report && for i in 1 2 3; do xelatex -interaction=nonstopmode main.tex; done)
```

9. 簡報：第一行把評估結果填進圖表，輸出到 `slides/deck/project/`（不進 git）。第二行產生簡報用的病灶影像，輸出到 `report/slides-images/`。
```
uv run --no-sync python slides/build.py
uv run --no-sync python report/export_slide_images.py
```

## 其他文件

- `docs/index.md`：文件索引。
- `docs/layout.md`：資料夾結構、執行方式、輸出位置。
- `docs/upstream.md`：官方程式碼、兩個 uv 環境、權重。
- `docs/distillation.md`：蒸餾進入點和文字項。
- `docs/evaluation.md`：評估設定、資料切分、指標。
- `docs/plan.md`：實驗表。

官方程式碼由 `scripts/fetch_upstream.sh` 抓到 `src/drifting-distillation/`，固定在 commit `9615f03`，不進 git，也不修改。
