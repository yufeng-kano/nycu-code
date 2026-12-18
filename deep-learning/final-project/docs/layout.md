# 資料夾結構、執行方式與協作規則

## 資料夾結構

```
final-project/
  docs/                      文件
  scripts/                   shell 進入點：環境、下載、執行、排隊
  configs/                   實驗設定檔，一個實驗一個檔
  src/
    drifting-distillation/   官方程式碼，由 script 取得，不進 git，不修改
    dermadrift/              自己的 Python 套件
  data/                      資料，不進 git
  outputs/                   實驗輸出，不進 git
  report/                    報告和簡報的原始檔
  envs/eg2/                  EmbeddingGemma 2 的 uv 環境（見 upstream.md）
  envs/gb10/{main,eg2}/      gb10c（aarch64、CUDA 13）的兩個 uv 環境，由 gb10_sync.sh 裝到那台機器（見 compute.md）
  pyproject.toml, uv.lock    uv 環境
```

專案根目錄只放上面這些，不新增其他資料夾。

## 執行方式

所有 Python 模組都經過 `scripts/run.sh` 執行，工作目錄固定是專案根目錄：

```
scripts/run.sh <module> [args...]
```

它把 `src/drifting-distillation` 和 `src` 加進 `PYTHONPATH` 再跑 `uv run python -m <module>`。官方模組寫 `src.<module>`，自己的模組寫 `dermadrift.<module>`。路徑一律相對於專案根目錄。

用到 EmbeddingGemma 2 的模組改用 `scripts/run_eg2.sh <module> [args...]`，其他都一樣，只是在 `envs/eg2` 的環境裡跑。

用到 GPU 的指令再包一層 `scripts/gpu.sh`（見 [compute.md](compute.md)）：

```
scripts/gpu.sh scripts/run.sh dermadrift.distill --config configs/<name>.args
```

設定檔是一個文字檔，內容就是命令列參數。

gb10c 上的工作經過 `scripts/gb10_sync.sh`（傳程式和資料）、`scripts/gb10_setup.sh`（在 gb10c 上建環境、下載權重）、`scripts/gb10_run.sh`（啟動、狀態、log、抓結果、停止）、`scripts/gb10_cc.sh`（給 Triton 用的 C 編譯器），見 [compute.md](compute.md)。

## 輸出位置

```
outputs/<dataset>/<run>/NNNN/*.png     蒸餾影像，一類一個資料夾
outputs/<dataset>/<run>/run-*.json     這次執行的紀錄
outputs/eval/<dataset>/<run>/          評估結果 JSON
outputs/tables/<dataset>.md, .csv      比較表，由 results_table.py 產生
outputs/analysis/                      特徵分析的結果
outputs/analysis/eg2_probe/            EmbeddingGemma 2 的特徵分析：summary.md、eval.json、embeddings/
outputs/smoke/<工作線>/                短測試的輸出，不算正式結果
outputs/logs/                          執行 log（gb10c 的 log 由 gb10_run.sh --logs 抓成 gb10c-<名稱>.log）
outputs/measurements/                  時間和記憶體的量測
data/dermamnist/raw/                   官方的 npz 原檔，1.1 GB
data/dermamnist/{train,val,test}/      轉換後的 DermaMNIST，一類一個資料夾
data/dermamnist/classes.json           類別編號、資料夾名、病名、各 split 的張數
data/distilled/<tag>/                  官方釋出的蒸餾影像
data/text/*.jsonl                      文字：類別名或 VLM 描述，一行一筆
data/text/*.pt                         文字特徵（SigLIP 2）
data/text/*_eg2.pt                     文字特徵（EmbeddingGemma 2）
report/make_figures.py                 報告的表和圖，全部從上面的結果檔產生
report/main.tex                        報告（XeLaTeX），數字全部來自 tables/numbers.tex 的巨集。不限頁數；每一句都要有資訊，不寫鋪陳、重複和客套
report/figures/*.pdf                   報告的圖（向量 PDF，印出寬度）
report/tables/*.tex                    報告的表和數字巨集（numbers.tex）
report/tables/results_table.md, .csv   results_table.py 的輸出，寫在這裡不寫 outputs/
report/export_slide_images.py          簡報用的影像（真實和蒸餾影像拼成的 JPG，不含文字），寫到 report/slides-images/（不進 git）
```

簡報是 claude.ai 的 Slides artifact（私人）。來源在 `slides/src/project/`（每頁一個 HTML、`deck.css`、`deck.json`）；`uv run --no-sync python slides/build.py` 把結果檔的數字填進圖表，寫到 `slides/deck/project/`（不進 git），再上傳到 artifact。影像由 `uv run --no-sync python report/export_slide_images.py` 產生後上傳；簡報裡的圖表是 HTML，數字來自 `outputs/eval/dermamnist/*/summary.json` 的測試集。

報告的圖表只由 `report/make_figures.py` 產生，不手抄數字：

```
uv run --no-sync --with matplotlib python report/make_figures.py
```

- 主環境沒有 matplotlib，`--with` 只加在這次執行，不改 `pyproject.toml` 和 `uv.lock`；`--no-sync` 不動 `.venv`。
- 不用 GPU。還沒有結果的 run 會跳過並列在 stdout，表裡顯示紅色「待補」，圖裡顯示 pending。結果出來後重跑一次就補上。
- 完成的判斷：評估要有 `summary.json`，ImageNette 要三個 seed 都有，蒸餾的類別要有 `done` 檔。

報告在 `report/` 裡編譯。這台機器沒有 latexmk，直接跑三次 xelatex（第二、三次補上交叉參照和總頁數）：

```
cd report && xelatex main.tex && xelatex main.tex && xelatex main.tex
```

- 內文的數字只用 `numbers.tex` 的巨集，不手打。還沒有結果的數字是紅色「待補」（`\pending`），要等結果出來才能寫的句子是紅色「待補：…」（`\todo`），要手動改寫。
- 字體從 `~/.local/share/fonts/apple` 讀（PingFang TC、SF Pro）。

描述檔每行的欄位是 path、label、text、model、seconds、input_tokens、output_tokens、images_per_call、siglip_tokens。失敗的請求寫在旁邊的 `.errors.jsonl`，批次的狀態寫在 `.batch.json`。

蒸餾影像的資料夾裡只能有類別資料夾和檔案。官方和 torchvision 都把每個子資料夾當成一個類別，所以評估結果不能放在裡面。

## 檔案歸屬

一個檔案只屬於一條工作線，別的工作線要改就回報，不自己動手。

| 工作線 | 檔案 |
|---|---|
| 環境與蒸餾 | `scripts/` 裡的環境、下載、執行、排隊、遠端機器（`colab_*`、`remote_*`、`gb10_*`、`guard_shared_gpu.py`）的 script，`src/dermadrift/distill.py`，`src/dermadrift/dermamnist.py`，`src/dermadrift/preload_weights.py`，`configs/` 裡的基準設定，`envs/gb10/`（gb10c 的環境），`envs/eg2/`（EmbeddingGemma 2 的環境；`run_eg2.sh`、`download_eg2_weights.sh` 屬於上面的執行和下載 script） |
| 評估 | `src/dermadrift/evaluate.py`，`src/dermadrift/select_random.py`，`src/dermadrift/results_table.py`，`scripts/eval_imagenette.sh` |
| 文字項 | `src/dermadrift/text_term.py`，`src/dermadrift/text_features.py`，`src/dermadrift/describe.py`，`src/dermadrift/text_probe.py`，`configs/` 裡的文字項設定，描述用的 prompt |
| encoder 與類別吸引項 | `src/dermadrift/attraction_check.py`，新增的 extractor，`src/dermadrift/embeddinggemma2.py` |
| 交付 | `report/` |

## 協作規則

- 只有主 session 可以 commit、改工作表、啟動超過幾分鐘的實驗。
- subagent 只寫程式和跑幾分鐘內的 smoke test，完整實驗的指令寫在回報裡。
- 不修改 `src/drifting-distillation/` 裡的任何檔案。`git -C src/drifting-distillation status` 必須乾淨。
- 資料只由 script 產生，不手動搬移或複製。
- 回報要列出沒有驗證的事項。

## API key

- API key 放在專案根目錄的 `.env`，這個檔案在 `.gitignore` 裡。`scripts/run.sh` 會自動讀它。
- 不印出、不記錄、不 commit `.env` 的內容。
- `.env` 可以由 script 傳到 Colab，只在那邊的工作需要 key 時才傳。
- nptu 是和正式服務共用的主機，不放 `.env`，也不放任何 token。
- VLM 只能用 `.env` 裡的 API key 呼叫。不用 Claude Code CLI 或訂閱額度產生資料。
