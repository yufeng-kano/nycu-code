# nycu-code

陽明交大的課程作業。每門課一個資料夾，每份作業一個子資料夾。

## 深度學習（`deep-learning/`）

PyTorch 實作。Lab 3 起每份都有 Kaggle 排名，附報告 PDF。

| 作業 | 主題 |
|------|------|
| [lab-1](deep-learning/lab-1) | PyTorch 基礎 |
| [lab-2](deep-learning/lab-2) | 二元分類 |
| [lab-3](deep-learning/lab-3) | Intel Image 半監督式影像分類 |
| [lab-4](deep-learning/lab-4) | CIHP 人體語意分割（U-Net、MiniSAM） |
| [lab-5](deep-learning/lab-5) | COCO 2017 子集 20 類物件偵測（YOLOv3） |
| [lab-6](deep-learning/lab-6) | Flowers102 影像生成（DDPM，U-Net 與 DiT） |
| [final-project](deep-learning/final-project) | 期末專題（進行中） |

## 雲端運算與服務架構（`cloud-computing-and-services-architecture/`）

| 作業 | 主題 |
|------|------|
| [hw2-docker-compose](cloud-computing-and-services-architecture/hw2-docker-compose) | 用 Docker Compose 跑三層式 Web 應用（nginx、Vue、Flask、SQLite） |
| [hw3-k3s](cloud-computing-and-services-architecture/hw3-k3s) | 把同一個應用搬到兩臺 VM 組成的 K3s 叢集 |

## 物聯網（`iot/`）

都以 [IoTtalk](https://iottalk.tw) 串接裝置。

| 作業 | 主題 |
|------|------|
| [hw3-m2-dummy](iot/hw3-m2-dummy) | 農場感測器數值經自建 Device Model 轉給 Dummy_Device |
| [hw4-linebot](iot/hw4-linebot) | LineBot 查詢溫溼度 |
| [hw5-timer](iot/hw5-timer) | Cyber Timer：在時間區間內點亮燈泡 |
| [hw6-bulb](iot/hw6-bulb) | Cyber Bulb：JavaScript 燈泡網頁接上 IoTtalk |
| [hw7-da-generator](iot/hw7-da-generator) | 用 DA Generator 串接微氣象站與 LineBot |
| [hw8-latency](iot/hw8-latency) | HTTP 與 MQTT 端到端延遲比較 |
| [hw9-web-latency](iot/hw9-web-latency) | 網頁經 Flask 進出 IoTtalk 的端到端延遲 |
| [hw10-dynamic-rc](iot/hw10-dynamic-rc) | 依 IDF 設定動態產生 Remote Control 網頁 |
| [hw11-weather-crawler](iot/hw11-weather-crawler) | 爬中央氣象署測站資料的虛擬微氣象站 |

## 資料科學軟體與計算實驗（`data-science-software-and-computation-experiments/`）

| 作業 | 主題 |
|------|------|
| [hw1](data-science-software-and-computation-experiments/hw1) | 用 NumPy 畫一張 1024×1024 影像 |
| [hw2](data-science-software-and-computation-experiments/hw2) | 用 pandas 分析 ATP 網球紀錄 |
| [hw3](data-science-software-and-computation-experiments/hw3) | Clustering 色彩量化與回歸還原 dithering |

## 注意

- 資料集、模型權重和 `*.csv` 不進 git，下載連結放在各作業的 `*-link.txt`。
- IoT 作業用到的 IoTtalk 範例程式是 git submodule，clone 時加 `--recurse-submodules`。
