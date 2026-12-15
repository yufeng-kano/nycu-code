# IoT HW11：網路爬蟲虛擬微氣象站（仁德）

爬中央氣象署仁德測站（`C0X16`）的最新觀測，把溫度、濕度、風速、雨量分別從 `Module2` 的 `Temperature1`、`Humidity1`、`WindSpeed`、`RainMeter` 送上 IoTtalk。

```
www.cwa.gov.tw/V8/C/W/Observe/MOD/24hr/C0X16.html
   │ requests + BeautifulSoup（crawler.py，每 10 分鐘爬一次）
   ▼
SA_weather.py ── Module2: Temperature1 / Humidity1 / WindSpeed / RainMeter ──▶ IoTtalk (class.iottalk.tw)
                                                                                  │ Join 1–4
SA_display.py ◀── DataServer: Temperature1-O / Humidity1-O / WindSpeed-O / RainMeter-O ─┘
   └─ print 4 個數值（代替 Dashboard，見下方說明）
```

## 檔案

| 檔案 | 用途 |
|---|---|
| `Dummy_Device_IoTtalk_v1_py/` | submodule，IoTtalk 官方 `DAI.py` / `DAN.py` / `csmapi.py` |
| `crawler.py` | 抓測站過去 24 小時表格，回傳最新一列的溫度、濕度、風速、當日累積雨量。單獨執行會印出結果 |
| `SA_weather.py` | `Module2` 端。4 個 IDF 共用一份快取，超過 10 分鐘才重新爬，每 60 秒推送一次 |
| `SA_display.py` | 接收端，`DataServer` 的 4 個 ODF，收到就印出數值和單位 |

## 1. IoTtalk GUI 設定（https://classgui.iottalk.tw）

1. Project：`315834011_HW11`
2. Model：`Module2`，只勾 `Humidity1`、`RainMeter`、`Temperature1`、`WindSpeed`
3. Model：`DataServer`，只勾 `Humidity1-O`、`RainMeter-O`、`Temperature1-O`、`WindSpeed-O`
4. Join 1–4：四個 IDF 各自連到同名的 ODF，Function 都用預設（disabled），數值原樣傳遞
5. 兩個方塊分別綁到 `xxxx.Module2`、`xxxx.DataServer`（`xxxx` 由伺服器產生，terminal 會印出 `Device name: ...`）。`device_id` 固定，之後重跑會自動綁回同一個方塊

## 2. 執行

clone 後先 `git submodule update --init`。開兩個 terminal，都在本資料夾執行：

```bash
uv run python crawler.py   # 只測爬蟲，印出最新一筆
```

```bash
# Terminal 1: virtual weather station (Module2)
PYTHONPATH=. uv run python Dummy_Device_IoTtalk_v1_py/DAI.py SA_weather
```

```bash
# Terminal 2: receiver (DataServer)
PYTHONPATH=. uv run python Dummy_Device_IoTtalk_v1_py/DAI.py SA_display
```

## 3. 驗證結果（2026-12-15）

氣象署 12/15 16:00 那筆：24.5 °C、相對濕度 71 %、風速 1.6 m/s（網頁預設顯示蒲福風級 2 級）、當日累積雨量 0.0 mm。

| 位置 | 溫度 | 濕度 | 風速 | 雨量 |
|---|---|---|---|---|
| `crawler.py` 爬到 | 24.5 | 71.0 | 1.6 | 0.0 |
| `curl https://class.iottalk.tw/315834011_HW11/<IDF>` | `[24.5]` | `[71.0]` | `[1.6]` | `[0.0]` |
| `SA_display.py` 收到 | 24.5 °C | 71.0 % | 1.6 m/s | 0.0 mm |

先前 11:25–15:15 連續執行，每小時都換成新的一筆（11:00 → 15:00）。中間有一次氣象署回 403，程式沿用上一筆，下一輪恢復。

## Dashboard

題目要求用 Dashboard 呈現資料，但教材沒有附網址。class 伺服器 port 5000 上有一個 dashboard（`http://class.iottalk.tw:5000`，Chrome 會強制改成 https 而打不開，要用 `http://140.113.164.131:5000`）。用教材上的帳號登入，回應是 `username or password is wrong`，所以這部分沒有完成。不確定是帳密有誤，還是這台不是課程要用的 Dashboard。

課程範例影片（farm 伺服器）的作法是：在 Dashboard 註冊測站後，IoTtalk 上會出現一台 `DataServer` 裝置，再把 IDF 接到它的 ODF。這裡先自己註冊一台 `DataServer`（`SA_display.py`）代替。class 伺服器另外還有一個 `Dashboard` model（`Widget1-O`–`Widget22-O`），實際該接哪一個要能登入後才能確認。

## 設計說明

- **不用 Selenium**：`OBS_Station.html?ID=C0X16` 本身只是空殼，表格由 JavaScript 從 `Observe/MOD/24hr/C0X16.html` 載入。這個片段是一般 HTML，直接用 requests 抓，不需要瀏覽器和對應版本的 chromedriver
- **只取有效單位**：溫度和風速的 `<td>` 各有兩個 `<span>`（°C/°F、m/s/蒲福風級），`.text` 會把兩個數字黏在一起，例如 `22.673`。這裡只取 `span.tem-C` 和 `span.wind_2`
- **缺值不推送**：氣象署用 `-` 表示缺值、`無觀測` 表示測站沒有這個項目。轉成 `None`，`DAI.py` 遇到 `None` 會跳過這次推送
- **爬取頻率**：仁德站每小時更新一次，每 10 分鐘爬一次就夠。`DAI.py` 每輪連續呼叫 4 個 IDF，只有第一個會觸發爬取，其他三個讀同一份快取，所以 4 個值一定來自同一筆觀測
- **推送頻率和爬取頻率分開**：每 60 秒推送一次快取值，讓接收端和 Dashboard 一直有資料，不必等下一筆觀測
- **雨量的意義**：`RainMeter` 送的是「當日累積雨量」，不是每小時雨量，與氣象署表格的欄位一致
- **測站代碼**：取自教材附的連結 `OBS_Station.html?ID=C0X16`，也和氣象署 `STMap.json` 裡「仁德」的 ID 相同
