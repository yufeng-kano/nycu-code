# 運算資源與 GPU 排隊

## 機器

| 機器 | GPU | 規則 |
|---|---|---|
| 本機 | RTX 3090 Ti，24 GB | 主要機器。時間和記憶體峰值以這台為準 |
| nptu（`ssh nptu`） | RTX 5070 Ti，16 GB | 正式服務的主機。服務一用到 GPU 就要立刻停掉我們的工作，記憶體上限 11 GB，一定要經過 guard 執行，不碰上面的容器 |
| gb10c（`ssh gb10c`） | NVIDIA GB10，aarch64，119 GB 統一記憶體 | 自己的容器，沒有 sudo、rsync、C 編譯器。只動 `~/final-project`，其他目錄、行程和容器都屬於別的工作。實驗 6 的設定比本機慢 2.3 倍，只有 MoCo-v3 慢 1.7 倍。蒸餾結果和本機不是同一條軌跡（見下面的跨機器檢查），還不能和本機的類別混用 |
| Google Colab（`colab` CLI） | A100 等，依可用性 | 付費，用 compute unit 計。同時最多兩個 session，一個 session 只跑一個實驗。session 存在就在扣 unit，工作結束或失敗都要立刻停掉 |

Colab 的規則：

- unit 只花在會留下結果的計算上。不另外跑量測用的工作，速度從正式工作的第 1,000 到 1,500 步讀出來。
- 整個流程先在 CPU session 上跑通。GPU session 一建立就由 script 一路跑到開始計算，中間不停下來。
- 速度不到本機 1.3 倍的 GPU 不用。
- `.env` 只在 Colab 上的工作需要 key 時才由 script 傳過去。DINOv3 的權重由 script 從本機快取傳，不需要 token。
- 環境用 `scripts/setup_env.sh` 在 VM 上重建，不用 VM 內建的 Python 和 torch。
- 結果由 script 抓回本機同一個 `outputs/` 路徑。

Colab 上跑 DermaMNIST 的蒸餾：

```
scripts/colab_job.sh <工作名> A100 --mirror <out_dir> --max-hours 2.3 --max-units 24 \
  --needs dermamnist,siglip2 [--upload data/text/<文字特徵>.pt] -- \
  scripts/colab_vm_dermadrift.sh scripts/run.sh dermadrift.distill \
  --config configs/dermamnist_dinov3.args configs/<設定>.args --classes 5 0 1 2 3 4 6
```

- `--needs` 列出要準備的資料和權重（imagenette、dermamnist、dinov3、siglip2、mocov3）。DermaMNIST 從本機上傳，454 MB 約 3 分鐘。SigLIP 2 和 MoCo-v3 不需要授權，在 VM 上下載，工作本身離線執行。
- `--max-units` 是這個工作最多能花的 unit，到了就停。`--mirror` 要等於設定檔最後生效的 `out_dir`。
- 狀態用 `scripts/colab_status.sh`，停止用 `scripts/colab_stop.sh <工作名>`（不帶名稱會停掉全部）。
- 這個帳號同時只能有一台 A100。GPU 沒有容量時 `colab new` 回 503，不扣 unit，supervisor 會一直重試到 `COLAB_NEW_RETRY_SECONDS` 為止。
- supervisor 在 session 建立時才從磁碟打包程式，排隊期間改到的檔案會被一起帶上去。

nptu 的做法：

- 只跑不需要授權的 encoder（CLIP、SigLIP 2、MoCo-v3）。不放 `.env` 和 token，也不登入 Hugging Face。
- 程式用 `scripts/remote_sync.sh nptu` 同步，DermaMNIST 用 `scripts/remote_sync_dermamnist.sh nptu` 從本機傳。有工作在跑時不同步程式。
- 權重在 nptu 上用 `CUDA_VISIBLE_DEVICES= scripts/download_weights.sh` 下載。DINOv3 一定失敗（需要授權），其他 encoder 印出 `OK` 就可以用。
- 工作用 `scripts/remote_run.sh nptu <名稱> --each-class "<類別...>" <指令> --gpu_memory_fraction 0.67` 啟動，一類一個工作，都在 guard 底下。同一支 script 的 `--status`、`--logs`、`--fetch`、`--stop` 用來看狀態、抓 log、抓結果、停止。
- 服務一用到 GPU，guard 就殺掉我們的工作。等服務安靜 15 分鐘、空出 11.5 GB 後，從最近的 checkpoint 接著跑（每 1,000 步存一次）。
- 服務會間歇佔用 GPU，完成時間估不準。要趕的結果不放 nptu。
- 量到的數字：CLIP 在 DermaMNIST 上每 100 步 12.8 秒，一類約 21 分鐘，記憶體約 7 GB。

gb10c 的做法：

- 程式和資料用 `scripts/gb10_sync.sh` 傳（tar 經過 ssh）。資料是 DermaMNIST 訓練集、`classes.json`、`descriptions_eg2.pt`、`descriptions.pt`，傳完比對兩邊的 sha256 清單（7,010 個檔，路徑和雜湊都要一樣）。有 `gb10_run.sh` 的工作在跑時，同步會拒絕執行。
- 環境用 `envs/gb10/main`、`envs/gb10/eg2` 兩個 uv 專案。同步時它們的 `pyproject.toml`、`uv.lock` 放到 gb10c 上 `~/final-project` 的根目錄和 `envs/eg2/`，所以 `scripts/run.sh`、`scripts/run_eg2.sh` 在那邊不用改。第一次同步後跑 `scripts/gb10_run.sh setup scripts/gb10_setup.sh`：裝 Python 3.14.11 和兩個環境、在 GPU 上跑 conv 和 matmul 對 CPU 的檢查、下載權重（DINOv3 一定失敗，其他印出 `OK`）。
- 工作用 `scripts/gb10_run.sh <名稱> <指令>` 啟動，在 gpu.sh 底下、脫離 ssh。同一支 script 的 `--status`、`--logs <名稱>`、`--fetch <outputs 路徑>`、`--stop <名稱>` 用來看狀態、抓 log、抓結果、停止。`--fetch` 只抓有 `done` 的類別資料夾，不覆蓋本機已有的資料夾，不抓 `checkpoint.pt`；路徑要給到放類別資料夾的那一層（例如 `outputs/dermamnist/mocov3_text_eg2_desc`），`done` 只檢查這一層底下的資料夾。`--stop` 只送訊號給這支 script 啟動的行程群組。
- gb10c 的 `~/.cache/huggingface/hub` 屬於 root，寫不進去。工作的 `HF_HOME` 設成 `~/final-project/data/hf-home`。
- gb10c 沒有 C 編譯器，Triton（`torch.compile`）要編譯小模組。`CC` 設成 `scripts/gb10_cc.sh`，它用 PyPI 上的 ziglang 0.17.1（`zig cc`，自帶 libc 標頭），從 uv 快取執行。Triton、Inductor 的快取和暫存檔都放在 `~/final-project/data/`。
- 不放 `.env` 和 token。MoCo-v3、EmbeddingGemma 2 不用授權，在 gb10c 上下載。

gb10c 的環境和本機 lock 不同的版本（逐一比對 `uv.lock`，兩個環境相同）：

| 套件 | 本機 | gb10c |
|---|---|---|
| torch、torchaudio | 2.10.0（PyPI，CUDA 12.8） | 2.10.0+cu130（PyTorch cu130 index，CUDA 13.0） |
| torchvision | 0.25.0 | 0.25.0+cu130 |
| cuda-bindings | 12.9.4 | 13.0.3 |
| nvidia-cublas | nvidia-cublas-cu12 12.8.4.1 | nvidia-cublas 13.1.0.3 |
| nvidia-cuda-cupti | nvidia-cuda-cupti-cu12 12.8.90 | nvidia-cuda-cupti 13.0.85 |
| nvidia-cuda-nvrtc | nvidia-cuda-nvrtc-cu12 12.8.93 | nvidia-cuda-nvrtc 13.0.88 |
| nvidia-cuda-runtime | nvidia-cuda-runtime-cu12 12.8.90 | nvidia-cuda-runtime 13.0.96 |
| nvidia-cudnn | nvidia-cudnn-cu12 9.10.2.21 | nvidia-cudnn-cu13 9.15.1.9 |
| nvidia-cufft | nvidia-cufft-cu12 11.3.3.83 | nvidia-cufft 12.0.0.61 |
| nvidia-cufile | nvidia-cufile-cu12 1.13.1.3 | nvidia-cufile 1.15.1.6 |
| nvidia-curand | nvidia-curand-cu12 10.3.9.90 | nvidia-curand 10.4.0.35 |
| nvidia-cusolver | nvidia-cusolver-cu12 11.7.3.90 | nvidia-cusolver 12.0.4.66 |
| nvidia-cusparse | nvidia-cusparse-cu12 12.5.8.93 | nvidia-cusparse 12.6.3.3 |
| nvidia-cusparselt | nvidia-cusparselt-cu12 0.7.1 | nvidia-cusparselt-cu13 0.8.0 |
| nvidia-nccl | nvidia-nccl-cu12 2.27.5 | nvidia-nccl-cu13 2.28.9 |
| nvidia-nvjitlink | nvidia-nvjitlink-cu12 12.8.93 | nvidia-nvjitlink 13.0.88 |
| nvidia-nvshmem | nvidia-nvshmem-cu12 3.4.5 | nvidia-nvshmem-cu13 3.4.5 |
| nvidia-nvtx | nvidia-nvtx-cu12 12.8.90 | nvidia-nvtx 13.0.85 |

- PyPI 的 torch 2.10.0 aarch64 wheel 沒有 CUDA，所以 torch 三個套件從 cu130 index 拿，版本號相同。其他套件用 `constraint-dependencies` 固定在本機 lock 的版本，結果全部相同。`colorama`（只有 Windows）和 `httpx2-jsfetch`（只有 emscripten）不在 aarch64 的 lock 裡。
- Python 3.14.11 和本機相同。gb10c 的 uv 0.13.9 沒有這個版本的下載，`gb10_setup.sh` 用 uv 快取裡的 uv 0.13.17 裝。
- torch 2.10.0+cu130 只編到 sm_120，GB10 是 12.1，載入時會警告。sm_120 的 kernel 在 12.1 上能跑：conv 和 matmul 對 CPU 的最大差約 1e-3 和 1.4e-4（輸入隨機，每次略不同），`torch.compile` 也能跑。
- 每次 `uv run` 都會重裝 nvidia-cusparselt-cu13 0.8.0（同一版本，log 裡的 `Uninstalled 1 package`、`Installed 1 package`）：這個 wheel 的標籤寫 `manylinux2014_sbsa`，uv 認不得，判定已裝的不符合 lock。從快取裝，約 2 ms，在 gpu.sh 的鎖裡、Python 啟動前發生，不影響執行中的工作。

跨機器檢查（MoCo-v3、不加文字、class 3、seed 0、300 步，和本機 `outputs/smoke/eg2-joint/xenv-main-a`、`-b` 同一條指令；結果在 `outputs/smoke/gb10/xenv_pixel_diff.json`，由 `outputs/smoke/gb10/compare.py` 產生）：

| 比較（10 張 PNG，0–255） | 最大差 | 平均差 |
|---|---|---|
| 本機 vs 本機重跑 | 1 | 0.0049 |
| gb10c vs gb10c 重跑 | 1 | 0.005 |
| gb10c vs 本機 | 83 | 12.46 |
| gb10c seed 0 vs gb10c seed 1 | 192 | 45.2 |

- 兩台機器各自可重現，但彼此不是同一條軌跡。第 0 步的 drifting field 就差在第四位（pos_field 68.952 vs 68.958），之後越差越大。差距約是換 seed 的四分之一。
- 原因沒有確認。排除的：讀影像的順序（官方程式把檔名排序後才讀）、資料（sha256 相同）、程式（MoCo-v3 路徑和本機那次執行相同）、權重（MoCo-v3 的 snapshot 和檔案 sha256 相同）。換 seed 讓第 0 步的 pos_field 移動 0.37（68.952 → 69.321），兩台機器只差 0.006，所以是數值捨入的差，不是亂數序列不同。可能的原因，都沒驗證：官方程式用 fp16 autocast 和 TF32，不同世代 GPU 的 kernel 捨入不同；cuDNN 9.10 和 9.15 選的演算法不同；aarch64 和 x86_64 的 CPU 計算路徑不同。
- 這超過「和本機重跑同一個數量級」的門檻，所以 gb10c 的類別不能當成和本機相同的結果混進實驗 6。要用的話，得先決定可以接受不同硬體的軌跡（像不同 seed），並在報告寫明。

Kaggle 的 CLI 沒有裝在本機，要用時再向使用者提出。


## 量到的數字

官方設定（DINOv3、每類 10 張、10,000 步）在本機蒸餾 ImageNette 的一個類別：

- 每 1,000 步約 163 秒，一個類別共 1,704 秒，約 28 分鐘。其中載入模型、算真實影像特徵、編譯約 50 秒。
- GPU 記憶體峰值 7,898 MiB（整張 GPU 的用量，每 2 秒量一次）。

官方 README 寫每類約 15 分鐘，本機比較慢。

同一個設定在 Colab 的 A100 上：每 100 步 8.2 秒（第 1,000 到 1,500 步），一個類別約 14 分鐘，是本機的 2 倍快。A100 每小時扣 9.59 unit，一個類別約 2.2 unit。從建立 session 到開始計算約 6 分鐘。

DermaMNIST 最大的類別 nv（4,693 張）記憶體峰值 10.7 GiB（完整 10,000 步的執行紀錄，`peak_memory_mib` 10,971），貼著 nptu 的 11 GB 上限，沒有餘裕，只在本機或 Colab 跑。

實驗 6、7（MoCo-v3 drifting 加第二個 encoder 的文字項，每步 10 個 view，`--text_views 10`，200 步的短測試推算，見 [distillation.md](distillation.md) 文字項一節）：

- EmbeddingGemma 2：nv 每 100 步 46 秒，一類約 77 分；df 約 66 分。整張 GPU 峰值 17.5 GB，只能在本機或 Colab 跑。7 類約 8 小時。
- SigLIP 2（對照）：nv 每 100 步 19.5 秒，一類約 32 分，整張 GPU 峰值 14.5 GB。7 類約 4 小時。
- 只有 MoCo-v3：nv 每 100 步 17.4 秒，一類約 29 分。
- gb10c，實驗 6 的設定，class 3（df），200 步（`outputs/smoke/gb10-eg2-c3`）：每 100 步 127 秒（本機 56 秒，是同一類 10,000 步完整執行的平均，本機 log 沒有時間戳；慢 2.3 倍），10,000 步約 3.5 小時。`max_memory_allocated` 峰值 16,472 MiB（本機同一類 16,509 MiB）；GB10 的 nvidia-smi 不回報記憶體用量，所以沒有整張 GPU 的數字。本機完整執行的 log 只有第 0、100、200 步，沒有同設定的 200 步本機短測試。cos 在第 0、100 步和本機相同（0.6576 vs 0.6577、0.6751 vs 0.6751），之後分開：gb10c 第 150 步已經 0.6903，高於本機第 200 步的 0.6864（gb10c 第 199 步 0.7109）。3.5 小時是 df（80 張）的推算；本機 nv（4,693 張）每 100 步比 df 慢約 16%，mel（779 張）預期介於兩者之間。
- gb10c，只有 MoCo-v3，class 3，300 步：96 秒，本機 57 秒。

評估：每類 10 張的 DermaMNIST 影像組，一個 seed 約 130 秒。官方蒸餾的 ImageNette 影像組，一個 seed 約 8 分鐘。

## 排隊

所有用到 GPU 的指令都包在 `scripts/gpu.sh` 裡：

```
scripts/gpu.sh <command> [args...]
```

它用 `flock` 拿 `outputs/.gpu.lock` 這個鎖，拿到才執行。同一張 GPU 同時只跑一個實驗，後送出的會等前一個跑完。

## 長實驗

- 本機和 nptu 一個工作只蒸餾一個類別，類別之間會放開 GPU 鎖。官方程式會跳過已完成的類別，中斷的類別會從 checkpoint 接著跑。
- Colab 一個 session 只跑一組實驗，所以同一組的類別放在同一個 process 裡依序跑。
- 長實驗由主 session 在背景啟動，log 寫到 `outputs/logs/`。
- 類別之間互不影響，同一組實驗的不同類別可以分到不同機器跑。
