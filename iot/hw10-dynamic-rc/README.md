# IoT HW10：動態 Remote Control 網頁（Flask + Jinja2 + Bootstrap）

依 IoTtalk GUI 裡 Remote_control 勾選的 IDF 種類和數量，由 Flask 後端用 Jinja2 動態產生控制頁面。支援 Keypad、Button、Color-I 三種，每種 0–9 個，外觀用 Bootstrap 5。

```
瀏覽器 GET /<device_id>
   │
Flask app.py ── csmapi.pull(device_id, 'profile')     → df_list（27 個 DF 的順序）
             └─ csmapi.pull(device_id, '__Ctl_O__')   → SET_DF_STATUS 旗標字串，例如 110000000 111000000 110000000
   │  旗標為 1 的 DF 依類型分組 → {'Keypad': [...], 'Button': [...], 'Color-I': [...]}
   ▼
Jinja2 remotecontrol.html ── for 迴圈產生每個元件
   │
瀏覽器點擊 ── csmapi.js PUT /<device_id>/<DF> ──▶ IoTtalk (class.iottalk.tw) ──▶ Join ──▶ ODF
```

## 檔案

| 檔案 | 用途 |
|---|---|
| `app.py` | Flask 後端。裝置不存在就註冊（`dm_name = Remote_control`，df_list 為 Keypad1–9、Button1–9、Color-I1–9）；已註冊就讀 profile 和 `__Ctl_O__`，把選取的 DF 名稱交給 template |
| `csmapi.py` | 課程附件 `get_selected_df.zip` 原檔，`ENDPOINT` 在 `app.py` 設定 |
| `templates/remotecontrol.html` | Jinja2 template。三種元件各用一個 `for` 迴圈產生，某類型數量為 0 時整區不顯示 |
| `static/RemoteControl.js` | 前端邏輯：點擊時讀元件的 `data-df` / `data-value` 呼叫 `csmapi.push`，右下角 toast 顯示送出結果；自選色、Deregister |
| `static/csmapi.js` | 課程附件 `RC_example.zip` 原檔 |
| `static/style.css` | Keypad 與色票的 3 欄 grid |

## 1. IoTtalk GUI 設定（https://classgui.iottalk.tw）

1. 執行 `app.py` 後先開一次 http://127.0.0.1:32767/315834011_HW10_RC ，頁面顯示 registered 表示裝置已註冊
2. Project：`315834011_HW10`
3. Model：`Remote_control`，選 Keypad × 2、Button × 3、Color-I × 2（數量可任意改，截圖用了 2/3/2 和 3/1/1 兩組）
4. 方塊會自動綁到官方的 `315834011_HW10` 裝置。點方塊名稱解除綁定，再點一次，從清單選 `315834011_HW10_RC`
5. 端到端驗證另加 `Bulb`（勾 Color-O），Join 2：`Color-I1` → `Color-O`，Function 用預設。Bulb 開 https://class.iottalk.tw/da/Bulb/ 並綁定

## 2. 執行

```bash
cd iot/hw10-dynamic-rc
uv run python app.py
```

開 http://127.0.0.1:32767/315834011_HW10_RC 。在 GUI 改元件數量後重新整理頁面，元件就會跟著變。

## 3. 驗證結果（2026-12-08）

每個元件點擊後，用 `curl https://class.iottalk.tw/315834011_HW10_RC/<DF>` 讀回 IoTtalk 收到的值。

| GUI 選取（Keypad / Button / Color-I） | `SET_DF_STATUS` | 頁面產生的元件 | 點擊 → 讀回 |
|---|---|---|---|
| 2 / 1 / 1 | `110000000 100000000 100000000` | Keypad1–2、Button1、Color-I1 | Keypad1「5」→ `[5]`、Keypad2「#」→ `[11]`、Button1 → `[1]`、Color-I1 藍 → `[0,0,255]`、自選色 → `[51,153,255]` |
| 1 / 3 / 2 | `100000000 111000000 110000000` | Keypad1、Button1–3、Color-I1–2 | Keypad1「*」→ `[10]`、Button2 / Button3 → `[1]`、Color-I2 黃 → `[255,255,0]` |
| 0 / 2 / 1 | `000000000 110000000 100000000` | 沒有 Keypad 區塊、Button1–2、Color-I1 | （只確認頁面） |
| 2 / 3 / 2 | — | 截圖 `iot-hw10-rc-k2-b3-c2.png` | Color-I1 紫 → Bulb 顯示 `rgb(102, 0, 255)` |
| 3 / 1 / 1 | `111000000 100000000 100000000` | Keypad1–3、Button1、Color-I1 | Keypad3「7」→ `[7]` |

每個值都只出現在被點擊的那個 DF，其他 DF 沒有新資料。在 GUI 關閉再開啟專案後，`__Ctl_O__` 沒有新增紀錄，頁面照常產生。

## 設計說明

- **傳 DF 名稱，不只傳數量**：範例 `app.py` 只算每種類型的數量，template 再用 `range` 產生 `Keypad{{i+1}}`。這裡直接把被選到的 DF 名稱傳進 template，每個元件綁定的 DF 一定是旗標為 1 的那一個
- **旗標對應 server 端的 df_list**：`SET_DF_STATUS` 的每個字元對應 `pull(profile)` 回傳的 df_list 順序。長度不一致就回 502，不猜測對應關係
- **取最新的 SET_DF_STATUS**：`__Ctl_O__` 的 samples 由新到舊排列。改數量後會多一筆，程式取第一筆 `SET_DF_STATUS`，不直接用 `samples[0]`
- **類型判斷**：用 `re.sub(r'\d+$', '', df_name)` 去掉結尾數字，`Color-I1` → `Color-I`。範例用前 4 個字元，Color-I 和其他名稱長度不同時容易出錯
- **device_id 和專案名稱分開**：GUI 加入 Remote_control 時會自動綁定一個以專案名稱命名的官方裝置，所以這裡用 `315834011_HW10_RC`，再手動改綁
- **送出的值**：Keypad 沿用 `Remote_control_origin` 的配置，`*` 送 10、`#` 送 11（修正原檔 `[11)` 的語法錯誤）；Button 和官方 RemoteControl 頁面一樣送 `[1]`（原檔 Button2 送 `[2]`）；Color-I 送 `[R, G, B]`，另外加了自選色
- **擋掉非裝置名稱的路徑**：瀏覽器會自動請求 `/favicon.ico`，範例的 `/<device_id>` 會把它當成裝置註冊到 class server。這裡只接受英數、底線和連字號，其他回 404
- **不用 inline onclick**：元件只帶 `data-df`、`data-value`，`RemoteControl.js` 用一個事件委派處理所有點擊，template 不必重複寫 `csmapi.push(...)`
- **Bootstrap 5**：用 card 包每個元件，grid 依螢幕寬度排成 1–4 欄。Keypad 和色票用 CSS grid 排成 3 欄
- **Color-I 接 Bulb 的初始顏色**：IDF 的 min/max 沒有設定（profile 的 `min_max` 是空的），IoTtalk 依收到的樣本推算每個維度的範圍再正規化。剛建好 Join 時，紫 `[102,0,255]` 在 Bulb 顯示成白色、紅色顯示成黃色。先送一次黑和白，範圍變成 0–255 之後，顏色就原樣傳遞。官方 RemoteControl 裝置的 `min_max` 也是空的，但這點沒有另外測試
