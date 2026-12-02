# IoT HW9：網頁 + Web Service + IoTtalk 端到端延遲

延伸 HW8。timestamp 由網頁產生，經 Flask 後端送進 IoTtalk，繞一圈回來後由另一個網頁算延遲。

```
sender.html ── POST /post_ts ──▶ Flask in_queue ──▶ IDF Dummy_Sensor ── MQTT ──▶ IoTtalk (class.iottalk.tw)
                                                                                     │ Join
receiver.html ◀── GET /get_ts ── Flask out_queue ◀── ODF Dummy_Control ◀── MQTT ─────┘
latency = (performance.timeOrigin + performance.now()) − ts
```

## 檔案

| 檔案 | 用途 |
|---|---|
| `Dummy_Device_IoTtalk_v1_py/` | submodule，IoTtalk 官方 `DAI.py` / `DAN.py` / `csmapi.py` |
| `Server.py` | Flask：`POST /post_ts` 放進 `in_queue`，`GET /get_ts` 從 `out_queue` 取出最舊一筆（空的回 `null`）。兩個 queue 都是 `deque`。同時提供 `web/` 底下的網頁 |
| `SA_web.py` | 給 `DAI.py` 載入的 SA。`Dummy_Sensor` 從 `in_queue` 取 timestamp 送上 IoTtalk，`Dummy_Control` 收回來放進 `out_queue`。註冊成功後在同一個 process 啟動 Flask |
| `web/sender.html` + `web/js/sender.js` | 每隔固定間隔（預設 500 ms）產生 timestamp 並 POST |
| `web/receiver.html` + `web/js/receiver.js` | 每 10 ms GET 一次，算延遲並以 console 格式顯示，上方顯示統計，可下載 CSV |
| `web/index.html` | 把 sender 和 receiver 以兩個 iframe 並排在同一個分頁 |
| `latency.csv` | 實測資料：序號、送出時間、收到時間、延遲（ms） |
| `analyze.py` / `latency_plot.png` | 算平均、標準差、CV，畫直方圖和逐筆延遲 |

投影片的檔名是 `SA.py`。submodule 資料夾裡已經有一個 `SA.py`，而 `DAI.py` 會先找自己的資料夾，所以這裡改名為 `SA_web.py`。

## 1. IoTtalk GUI 設定（https://classgui.iottalk.tw）

1. Project：`315834011_HW9`
2. Model：`Dummy_Device`，勾 `Dummy_Sensor` 和 `Dummy_Control`
3. Join：`Dummy_Sensor` → `Dummy_Control`，Function 都用預設（disabled / x1），數值原樣傳遞（GUI 自動命名為 Join 2）
4. 兩個方塊都綁到同一個裝置（`device_id = 315834011_HW9`）

## 2. 執行

```bash
cd iot/hw9-web-latency
PYTHONPATH=. uv run python Dummy_Device_IoTtalk_v1_py/DAI.py SA_web
```

註冊成功後開 http://127.0.0.1:5050/index.html ，在左邊 Sender 按 Start。送滿 `Samples`（預設 120）筆自動停止。單獨的頁面是 `/sender.html` 和 `/receiver.html`。

```bash
uv run python analyze.py   # 讀 latency.csv，輸出統計並畫 latency_plot.png
```

## 3. 結果（2026-12-02，MacBook 用 Wi-Fi，每 500 ms 送一筆）

| 樣本數 | 平均延遲 | 標準差 | CV | 中位數 | 最小 | 最大 |
|---|---|---|---|---|---|---|
| 120 | 46.1 ms | 39.5 ms | 0.857 | 30.2 ms | 12.7 ms | 206.7 ms |

![latency](latency_plot.png)

- **送出 120 筆、收到 120 筆**，SA 沒有印出任何 stale sample，表示 timestamp 經過 IoTtalk 後數值沒有被改動
- **大部分樣本在 15–40 ms**，中位數 30 ms
- **高延遲成串出現**：第 26–31、66–71、74–78、98–101 筆都是連續幾筆一起升高（例如 66–71 筆從 49 ms 升到 151 ms），之後掉回 20 ms 左右。這些樣本把平均拉到 46 ms，CV 也因此偏高。原因沒有另外量測，推測是網路端（Wi-Fi 或 broker）暫時變慢，不是單一請求的處理成本
- **延遲組成**：POST 往返、IDF 輪詢等待（≤ 10 ms）、MQTT 上傳、IoTtalk 處理、MQTT 推送、receiver 輪詢等待（≤ 10 ms）、GET 往返。兩段輪詢最多加 20 ms，平均約 10 ms

## 設計說明

- **時間同步**：作業要求 sender 和 receiver 在同一台電腦。兩個頁面都用 `performance.timeOrigin + performance.now()`，是同一個系統時鐘換算的絕對時間
- **同一個 process**：`in_queue`、`out_queue` 是記憶體裡的 `deque`，Flask 必須和 IDF/ODF 函式在同一個 process。`on_register` 本來就在 DAI 的 daemon thread 執行，直接在裡面跑 `app.run(use_reloader=False)`
- **IDF 輪詢間隔**：`DAI.py` 每個 `exec_interval` 呼叫一次 IDF，一次只送一筆。設成 0.01 秒，遠小於 sender 的 500 ms，`in_queue` 不會累積
- **過濾舊資料**：和 HW8 一樣用 `sent` 集合記錄本次送出的 timestamp，收到不在集合裡的值就跳過
- **不用 CORS**：投影片用 Flask-CORS 讓直接開啟的 HTML 檔能呼叫 API。這裡網頁由同一個 Flask 提供，和 API 同源，不需要 CORS
- **兩頁並排**：Chrome 會把背景分頁的 `setTimeout` 節流到約 1 秒。`index.html` 把兩頁放在同一個可見分頁，實測 sender 間隔 500.1–508.8 ms，沒有被節流
- **時間解析度**：Chrome 的 `performance.now()` 精度約 0.1 ms，對毫秒等級的延遲量測足夠
- **Flask 的 request log**：receiver 每 10 ms 打一次 API，`Server.py` 把 werkzeug 的 log 等級調到 WARNING，避免終端機被逐筆請求洗版
