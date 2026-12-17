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

Kaggle 的 CLI 沒有裝在本機，要用時再向使用者提出。


## 量到的數字

官方設定（DINOv3、每類 10 張、10,000 步）在本機蒸餾 ImageNette 的一個類別：

- 每 1,000 步約 163 秒，一個類別共 1,704 秒，約 28 分鐘。其中載入模型、算真實影像特徵、編譯約 50 秒。
- GPU 記憶體峰值 7,898 MiB（整張 GPU 的用量，每 2 秒量一次）。

官方 README 寫每類約 15 分鐘，本機比較慢。

同一個設定在 Colab 的 A100 上：每 100 步 8.2 秒（第 1,000 到 1,500 步），一個類別約 14 分鐘，是本機的 2 倍快。A100 每小時扣 9.59 unit，一個類別約 2.2 unit。從建立 session 到開始計算約 6 分鐘。

DermaMNIST 最大的類別 nv（4,693 張）記憶體峰值 13.7 GB，超過 nptu 的 11 GB 上限，只能在本機或 Colab 跑。

評估：每類 10 張的 DermaMNIST 影像組，一個 seed 約 130 秒。官方蒸餾的 ImageNette 影像組，一個 seed 約 8 分鐘。

## 排隊

所有用到 GPU 的指令都包在 `scripts/gpu.sh` 裡：

```
scripts/gpu.sh <command> [args...]
```

它用 `flock` 拿 `outputs/.gpu.lock` 這個鎖，拿到才執行。同一張 GPU 同時只跑一個實驗，後送出的會等前一個跑完。

## 長實驗

- 一個工作只蒸餾一個類別。官方程式會跳過已完成的類別，中斷的類別會從 checkpoint 接著跑。
- 長實驗由主 session 在背景啟動，log 寫到 `outputs/logs/`。
- 類別之間互不影響，同一組實驗的不同類別可以分到不同機器跑。
