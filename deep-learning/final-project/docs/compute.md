# 運算資源與 GPU 排隊

## 機器

| 機器 | GPU | 規則 |
|---|---|---|
| 本機 | RTX 3090 Ti，24 GB | 主要機器。時間和記憶體峰值以這台為準 |
| nptu（`ssh nptu`） | RTX 5070 Ti，16 GB | 正式服務的主機。服務一用到 GPU 就要立刻停掉我們的工作，記憶體上限 11 GB，一定要經過 guard 執行，不碰上面的容器 |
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

Kaggle 的 CLI 沒有裝在本機，要用時再向使用者提出。


## 量到的數字

官方設定（DINOv3、每類 10 張、10,000 步）在本機蒸餾 ImageNette 的一個類別：

- 每 1,000 步約 163 秒，一個類別共 1,704 秒，約 28 分鐘。其中載入模型、算真實影像特徵、編譯約 50 秒。
- GPU 記憶體峰值 7,898 MiB（整張 GPU 的用量，每 2 秒量一次）。

官方 README 寫每類約 15 分鐘，本機比較慢。

同一個設定在 Colab 的 A100 上：每 100 步 8.2 秒（第 1,000 到 1,500 步），一個類別約 14 分鐘，是本機的 2 倍快。A100 每小時扣 9.59 unit，一個類別約 2.2 unit。從建立 session 到開始計算約 6 分鐘。

DermaMNIST 最大的類別 nv（4,693 張）記憶體峰值 13.7 GB，超過 nptu 的 11 GB 上限，只能在本機或 Colab 跑。

實驗 6、7（MoCo-v3 drifting 加第二個 encoder 的文字項，每步 10 個 view，`--text_views 10`，200 步的短測試推算，見 [distillation.md](distillation.md) 文字項一節）：

- EmbeddingGemma 2：nv 每 100 步 46 秒，一類約 77 分；df 約 66 分。整張 GPU 峰值 17.5 GB，只能在本機或 Colab 跑。7 類約 8 小時。
- SigLIP 2（對照）：nv 每 100 步 19.5 秒，一類約 32 分，整張 GPU 峰值 14.5 GB。7 類約 4 小時。
- 只有 MoCo-v3：nv 每 100 步 17.4 秒，一類約 29 分。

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
