# 蒸餾進入點與插入位置

## 官方程式怎麼算

蒸餾一次只處理一個類別。每一步：

1. 把 10 張合成影像各做 10 個隨機增強，得到 100 個 view。
2. 用 encoder 算出這 100 個 view 的特徵。
3. 每個 view 被拉向該類別的真實影像特徵（吸引），被推離其他 99 個 view（排斥）。
4. 兩個力量相加得到每個 view 該往哪裡移動，用這個方向更新合成影像。

真實影像的特徵在開始前一次算完，每一步都用全部，沒有抽 batch。

對應的程式位置（都在 `src/drifting-distillation/src/distillation/`）：

| 位置 | 內容 |
|---|---|
| `optimize_image.py` 的 `main` | 解析參數，建立 extractor 和 loss 函式，逐類呼叫 `distill_class` |
| `optimize_image.py` 的 `distill_class` | 一個類別的完整蒸餾迴圈。`extractor` 和 `loss_fn` 是參數 |
| `drifting.py` 的 `drifting_loss` | 對每一種特徵呼叫 `loss_fn` 再相加 |
| `drifting.py` 的 `single_feature_loss` | 一種特徵的吸引和排斥。溫度是參數 `temps` |
| `drifting.py` 的 `_compute_V` | 吸引和排斥的權重。softmax 同時對真實影像和 view 正規化 |

## 自己的進入點

`src/dermadrift/distill.py` 重做官方 `main` 做的事，然後呼叫官方的 `distill_class`。官方檔案不改。

它多做三件事：

- 參數可以從設定檔讀（`--config configs/<name>.args`）。參數類別繼承官方的 `ImageArgs`。
- 每個類別跑完後寫一份紀錄到 `outputs/<dataset>/<run>/run-<時間>.json`：完整參數、官方 commit、本 repo 的 commit 和 git diff、seed、每類的時間、記憶體峰值。記憶體峰值用 `torch.cuda.max_memory_allocated` 量。
- `--text_weight` 大於 0 時啟用文字項（見下）。

沒有啟用文字項時，走的程式路徑和官方指令相同。影像不會逐像素相同：官方指令自己重跑兩次，200 步後最大就差 8 到 10（0 到 255 的尺度）。原因是 GPU 上 attention 和 grid sample 的反向運算沒有決定性的實作。實測我們的進入點和官方的差異落在同一個範圍，第 0 步的 loss 完全相同。

進入點要求專案根目錄是 git repo，因為執行紀錄會記下 commit 和 diff。

## DermaMNIST 的設定

設定檔是 `configs/dermamnist_dinov3.args`，照官方 ImageNette 的做法：noise 初始化、每類 10 張、10,000 步。只改一個參數：

- `--res 224`：DermaMNIST 原圖就是 224 px。官方預設會先放大到 256 再中心裁成 224，每邊裁掉 12.5%，病灶邊緣會被裁掉。評估時的驗證和測試影像也是 224 px 不裁切，兩邊一致。

其他 encoder 的設定檔疊在這個檔案後面，只改 `--backbone` 和 `--out_dir`。

最大類別 nv 有 4,693 張真實影像，記憶體峰值 10.7 GiB（完整 10,000 步的執行紀錄，`peak_memory_mib` 10,971），ImageNette 一類是 7.4 GB。nv 貼著 nptu 的 11 GB 上限，沒有餘裕，不在 nptu 跑。這是 DINOv3 的數字。

MoCo-v3 的設定檔是 `configs/dermamnist_mocov3.args`，輸出到 `outputs/dermamnist/mocov3_noise_ipc10`。MoCo-v3 的位置編碼固定在 224 px，輸入必須是 224 px，`--res 224` 剛好符合。本機 300 步的短測試：

| 類別 | 真實影像 | 記憶體峰值（`max_memory_allocated`） | 每 100 步（第 100 到 250 步） |
|---|---|---|---|
| nv（5） | 4,693 | 10,869 MiB | 17.1 秒 |
| df（3） | 80 | 5,238 MiB | 14.5 秒 |

nv 的峰值離 nptu 的上限（16 GB 的 0.67，約 10.9 GB）只差幾十 MiB，而且這個數字還不含 PyTorch 保留未用的記憶體，所以 nv 不放 nptu。df 的峰值 5.2 GB，放得進。其他類別沒有量。本機的 `--gpu_memory_fraction 0.67` 是 24 GB 的 0.67，約 16.4 GB，不等於 nptu 的上限，所以 df 跑完只說明峰值，不說明 nptu 上的情況。

## 插入位置

| 要改的東西 | 做法 | 要不要 monkey patch |
|---|---|---|
| 每個類別不同的溫度 | 每個類別分開執行，各給不同的 `--temps` | 不用 |
| 吸引或排斥的權重 | 寫自己的 `loss_fn` 傳給 `distill_class` | 不用 |
| 新的 encoder | 寫自己的 extractor 傳給 `distill_class` | 不用 |
| 文字項 | 換掉 `optimize_image` 模組裡的 `drifting_loss` | 要 |

文字項要 patch 的原因：`distill_class` 的迴圈直接呼叫 `drifting_loss`，而 `loss_fn` 拿不到類別，也分不出哪個特徵是整張圖的向量。

要 patch 的名稱是 `src.distillation.optimize_image.drifting_loss`。`optimize_image` 用 `from .drifting import drifting_loss` 把名稱綁進自己的模組，所以 patch `drifting` 模組沒有用。

## 文字項

文字項需要每個 view 在圖文共同空間裡的影像向量。`--text_backbone` 決定這個向量從哪裡來：

| `--text_backbone` | 影像向量 | drifting 的 encoder | 執行方式 |
|---|---|---|---|
| 不設（舊設計） | drifting 的 encoder 自己的 SigLIP 2 `pooler_output` | 只能是 `--backbone siglip2 --mode cls_grid` | `scripts/run.sh` |
| `siglip2` | 另外載入一個凍結的 SigLIP 2，取 `pooler_output` | 任何 backbone，例如 MoCo-v3 | `scripts/run.sh` |
| `embeddinggemma2` | 另外載入一個凍結的 EmbeddingGemma 2 影像端（`dermadrift.embeddinggemma2.EmbeddingGemma2Image`），768 維 | 任何 backbone | `scripts/run_eg2.sh` |

不設的時候：

- SigLIP 2 的整張圖向量是 `pooler_output`，可以直接和文字向量比 cosine 相似度。
- 官方的 `cls_grid` 模式把這個向量放在每張圖的第 0 個位置，後面接所有 patch 的特徵。所以文字項不用多跑一次 encoder。
- 程式路徑和加入 `--text_backbone` 之前相同，舊設計的設定檔照舊能跑。
- SigLIP 2 的文字端最多 64 個 token，描述要短。

設了的時候：

- 第二個 encoder 只給文字項用，吃的是同一步裡 drifting 的 encoder 看到的那 100 個 view，梯度經過它傳回合成影像。
- `siglip2` 用官方 SigLIP 2 extractor 的 `cls` 模式。它的輸出和 `cls_grid` 第 0 個位置是同一個量（CPU 上實測差 0）。
- 第二個 encoder 在官方迴圈的 fp16 autocast 裡被呼叫。SigLIP 2 就用 fp16，和舊設計相同。`EmbeddingGemma2Image` 自己換成 bf16 autocast，預算預設 70（見下面 EmbeddingGemma 2 一節）。
- 每個 process 只載入一次，各類別共用。
- `--text_chunk_views K` 讓第二個 encoder 每次只算 K 個 view，並用 activation checkpointing。loss 和梯度與一次算 100 個相同（CPU 上實測梯度差 4e-10），記憶體較少，但多一次 forward。預設不切。
- `--text_views K`（2026-12-18 裝進 `src/dermadrift`）：每步只把前 K 個 view 送進第二個 encoder，文字項是這 K 個的平均。官方迴圈用 `x.repeat(augs, ...)` 排 view，增強是逐張做、不換順序，所以前 10 個是 10 張圖各 1 個。K 必須是 `--num_images` 的倍數，否則有些圖拿不到文字項的梯度。提議實驗 6 和 7 都用 `--text_views 10`，兩者才能比；還沒決定。不設就是全部 100 個。
- `--text_soft_tokens N`：EmbeddingGemma 2 的 vision token 預算，預設 70。實驗 6 用 140，原因見 [plan.md](plan.md)。
- loss、權重、遞減方式、log 行都和舊設計相同。執行紀錄的 `args` 會記下 `text_backbone` 和 `text_chunk_views`。

文字特徵檔要和 `--text_backbone` 對上，`enable` 會檢查：`siglip2` 要求 `model` 是 `google/siglip2-base-patch16-224`，且沒有 `backbone` 鍵或 `backbone` 是 `siglip2`。`embeddinggemma2` 要求 `backbone` 是 `embeddinggemma2`。兩者都是 768 維，維度對不上檔名，所以主要靠這兩個鍵。維度另外用一張全黑影像跑一次 encoder 檢查。

| 設定檔（疊在 `dermamnist_dinov3.args`、`dermamnist_mocov3.args` 之後） | 文字特徵 | 輸出 |
|---|---|---|
| `configs/dermamnist_mocov3_text_siglip2_desc.args` | `data/text/descriptions.pt` | `outputs/dermamnist/mocov3_text_siglip2_desc` |
| `configs/dermamnist_mocov3_text_eg2_desc.args` | `data/text/descriptions_eg2.pt` | `outputs/dermamnist/mocov3_text_eg2_desc` |

```
scripts/gpu.sh scripts/run.sh dermadrift.distill --config configs/dermamnist_dinov3.args configs/dermamnist_mocov3.args configs/dermamnist_mocov3_text_siglip2_desc.args
scripts/gpu.sh scripts/run_eg2.sh dermadrift.distill --config configs/dermamnist_dinov3.args configs/dermamnist_mocov3.args configs/dermamnist_mocov3_text_eg2_desc.args
```

本機 3090 Ti 的短測試（MoCo-v3 drifting，SigLIP 2 文字項，逐張描述，`outputs/smoke/mocov3-text-*`）：

| 類別 | 步數 | 記憶體峰值（`max_memory_allocated`） | 每 100 步 | cos（第 0 步 → 最後一步） |
|---|---|---|---|---|
| nv（5），4,693 筆文字 | 200 | 12,767 MiB | 37 秒（第 50 到 150 步） | 0.1501 → 0.1592 |
| df（3），80 筆文字 | 100 | 10,083 MiB | 35 秒 | 0.1236 → 0.1332 |
| df，權重 1e-9（對照） | 100 | 10,083 MiB | 35 秒 | 0.1236 → 0.1279 |
| df，`--text_chunk_views 25` | 100 | 6,762 MiB | 42 秒 | 0.1236 → 0.1332 |

- 第二個 encoder 讓每步的時間變成約兩倍：只有 MoCo-v3 時每 100 步 17 秒。照比例推，10,000 步一類約 1 小時，沒實跑。
- 第 0 步的 drifting 部分和只有 MoCo-v3 的短測試相同（nv 的 pos_field 都是 71.8291），文字的 cos 和舊設計相同（nv 0.1501，df 0.1236），因為第 0 步的 view 相同。
- 切成 25 個一組時，記憶體少 3.3 GB，cos 和不切時一樣。
- EmbeddingGemma 2 當文字項（預算 70，bf16，df，20 步，`outputs/smoke/mocov3-text-eg2-df*`）：100 個 view 一次算會超過 24 GB。`--text_chunk_views 25` 跑得完，峰值 19,484 MiB，每步約 3.4 秒，是只有 MoCo-v3 的 20 倍。照比例推，10,000 步一類約 9.5 小時，沒實跑。nv 每次 25 個沒量；它的 MoCo-v3 部分比 df 多約 5.6 GB，25 個一組可能放不下。nv 每次 10 個實跑 20 步，峰值 14,892 MiB（`outputs/smoke/eg2-verify-nv`）。設定檔改成每次 10 個。
- EmbeddingGemma 2 的 cos 從 0.67 起跳（SigLIP 2 約 0.12 到 0.15）。它的影像向量彼此就很像（不同影像平均 0.90），兩個 encoder 的 cos 不能直接比大小。
- CPU 上 4 個 view、預算 70 時，EmbeddingGemma 2 切和不切的梯度完全相同。

每步 10 個 view 的短測試（`--text_views 10`，不切，200 步，本機 3090 Ti，`outputs/smoke/eg2-joint/`，`driver.sh` 和 `summarize.py`）。每 100 步的秒數取第 50 到 199 步的 log 時間，不含載入；一類 10,000 步的時間是照比例推的，再加約 1 到 2 分鐘載入：

| 執行 | 每 100 步 | 一類 10,000 步 | 記憶體峰值（`max_memory_allocated` / 整張 GPU） | cos（第 0 → 50 → 100 → 150 → 199 步） |
|---|---|---|---|---|
| nv，MoCo-v3 + EmbeddingGemma 2，權重 1 | 46.3 秒 | 77 分 | 14,837 / 17,471 MiB | 0.6929 → 0.6973 → 0.7081 → 0.7131 → 0.7411 |
| df，MoCo-v3 + EmbeddingGemma 2，權重 1 | 39.6 秒 | 66 分 | 12,168 / 14,671 MiB | 0.6618 → 0.6703 → 0.6905 → 0.7061 → 0.7100 |
| df，同上，權重 1e-6（對照） | 43.6 秒 | 73 分 | 12,165 / 14,684 MiB | 0.6618 → 0.6688 → 0.6852 → 0.6910 → 0.6958 |
| nv，MoCo-v3 + SigLIP 2，權重 1 | 19.5 秒 | 32 分 | 11,235 / 14,486 MiB | 0.1515 → 0.1504 → 0.1526 → 0.1565 → 0.1599 |
| nv，只有 MoCo-v3 | 17.4 秒 | 29 分 | 10,864 / 11,358 MiB | 無 |

- 每步 10 個 view 時，EmbeddingGemma 2 每 100 步多花約 22 到 29 秒，一類約 66 到 77 分。7 類約 8 小時。SigLIP 2 對照一類約 32 分，7 類約 4 小時。全部是推算，完整 10,000 步沒跑過。
- 權重 1e-6 的 cos 也從 0.6618 升到 0.6958：MoCo-v3 的 drifting 自己就會讓 EmbeddingGemma 2 的 cos 上升。權重 1 多升 0.014（0.7100）。各只跑一次、200 步，不能當成效果。
- 兩個權重的秒數差 4 秒，是量測的雜訊（權重 1e-6 一樣要算 EmbeddingGemma 2）。
- 第 0 步的 pos_field 和只有 MoCo-v3 時相同（nv 71.8291）。
- wins：nv 每次 log 有 6 到 9 筆描述各至少贏到一個 view，df 4 到 9 筆。

兩個環境的對照（docs/plan.md 要求）：只有 MoCo-v3、class 3、`--seed 0`、300 步，主環境（`scripts/run.sh`）和 EmbeddingGemma 2 環境（`scripts/run_eg2.sh`）各跑兩次，比最後 10 張 PNG（0 到 255）：

| 比較 | 最大差 | 平均差 | 有差的像素比例 |
|---|---|---|---|
| 主環境 vs 主環境（重跑） | 1 | 0.0049 | 0.49% |
| EG2 環境 vs EG2 環境（重跑） | 1 | 0.0043 | 0.43% |
| 主環境 vs EG2 環境（4 組） | 1 | 0.0039 到 0.0051 | 0.39% 到 0.51% |

兩個環境的差異和重跑差異一樣大：最大都是 1，只有取整的差。實驗 6 可以和主環境跑的 MoCo-v3 基準比。只測了 300 步、一個類別。

文字特徵由 `src/dermadrift/text_features.py` 事先算好存檔：

```
{"model": str, "texts": list[str], "labels": Tensor[N], "features": Tensor[N, C]}
```

`labels` 是每筆文字所屬的類別，`features` 已經正規化成長度 1。EmbeddingGemma 2 的檔案（`data/text/*_eg2.pt`）多一個鍵 `"backbone": "embeddinggemma2"`。文字來源有四種：

| 檔案 | 筆數 | 內容 |
|---|---|---|
| `data/text/class_names.pt` | 7 | 每類一句，固定模板加病名 |
| `data/text/class_bank.pt` | 28 | 每類 4 句：模板、只有病名、另一種模板、外觀的白話描述。字串寫在 `text_features.py`，用 `--class_bank` 產生 |
| `data/text/descriptions_pilot.pt` | 210 | 每類 30 張的 VLM 描述 |
| `data/text/descriptions.pt` | 7,007 | 全部訓練影像的 VLM 描述 |

描述由 `describe.py` 呼叫 Claude Opus 5.5 產生，一次一張，prompt 不給類別、不要診斷。

事前在驗證集上的檢查（`outputs/analysis/text_probe/summary.md`）：用文字直接分類影像，類別文字庫的 AUROC 是 67.6，類別名 64.9，每類 30 筆描述 61.5。文字帶的類別訊號弱，描述比類別文字庫更弱。

開啟文字項時，log 多一行，列出 drifting loss、文字 loss、cosine、權重，以及每句同類文字被多少個 view 取為最像的那一句。

文字項的 loss：每個 view 找同類別裡和它最像的那筆文字，loss 是 `1 - cosine 相似度` 的平均，乘上 `--text_weight` 後加到原本的 loss。

`src/dermadrift/text_term.py` 提供兩個函式給進入點用：

```python
def enable(args: Args, class_idx: int, extractor: nn.Module) -> nn.Module: ...
def disable() -> None: ...
```

`enable` 回傳要傳給 `distill_class` 的 extractor，並換掉 `drifting_loss`。`disable` 把 `drifting_loss` 換回來。進入點在每個類別前後各呼叫一次。

### EmbeddingGemma 2

`google/embeddinggemma-2` 只能在 `envs/eg2` 的環境裡跑（見 [upstream.md](upstream.md)），用 `scripts/run_eg2.sh`。

它怎麼算一張圖的向量：

1. 影像處理器把圖等比例縮放到 token 預算允許的最大尺寸。224 px 的 DermaMNIST 影像在預設預算 280 下放大成 768 px，切成 16 px 的 patch，每 3×3 個 patch 合成一個 soft token，共 256 個。預算 70 時是 384 px、64 個。
2. 影像 encoder 輸出 soft token，送進文字的 Transformer，和文字 token 走同一條路。
3. 每個 token 的最後一層輸出線性投影到 768 維，對所有 token 取平均，正規化成長度 1。

文字也走第 2、3 步，前面可以加任務前綴（例如 `task: search result | query: `）。圖不加前綴。

文字特徵檔由 `text_features.py --backbone embeddinggemma2` 產生，格式和 SigLIP 2 的相同，多兩個鍵：`"backbone": "embeddinggemma2"` 和 `"prompt_name"`。檔名一律是 `*_eg2.pt`，不會蓋掉 SigLIP 2 的檔案：

| 檔案 | 筆數 |
|---|---|
| `data/text/class_names_eg2.pt` | 7 |
| `data/text/class_bank_eg2.pt` | 28 |
| `data/text/descriptions_eg2.pt` | 7,007 |

前綴用 `none`（不加）。6 個候選（none、Classification、Clustering、SentenceSimilarity、SearchQuery、Document）在 val 上比三種文字來源的 AUROC 平均，none 最高。

特徵分析（實驗 5，`outputs/analysis/eg2_probe/summary.md`，和 text_probe 同一批影像、同一套指標，val 上）：

| 項目 | EmbeddingGemma 2 | SigLIP 2 | 差（95% 區間） |
|---|---|---|---|
| 線性探針 balanced accuracy | 68.6 | 72.6 | -4.0（-10.6 到 +2.4） |
| k-NN 5 balanced accuracy | 64.6 | 58.1 | |
| 類別名 AUROC | 60.5 | 64.9 | -4.5（-7.5 到 -1.6） |
| 4 句類別文字庫 AUROC | 70.2 | 67.6 | +2.6（-1.5 到 +6.5） |
| 試點描述 210 筆 AUROC | 68.6 | 61.5 | +7.1（+3.2 到 +11.0） |
| 全部描述 7,007 筆 AUROC | 63.8 | 63.1 | +0.7（-3.9 到 +5.2） |

DINOv3 的線性探針是 74.2，CLIP 66.5。k-NN 沒有算信賴區間。

- 影像特徵和 SigLIP 2 同一級。
- 實驗 6 用的全部 7,007 筆描述，AUROC 和 SigLIP 2 打平；balanced accuracy 31.9 對 19.7（+12.3，區間 +7.0 到 +17.5）。
- 這組描述在 bkl 的 AUROC 只有 39，低於 50（SigLIP 2 是 62）。實驗 6 會把 bkl 的合成影像拉向這組描述。
- 試點描述上比 SigLIP 2 好，類別名比 SigLIP 2 差。
- 預算降到 70 時線性探針掉到 58.0，文字 AUROC 掉 5 到 9 點。前綴在預算 70 時也是 none 最好。
- 實驗 6 用預算 70。這時全部 7,007 筆描述的 AUROC 是 57.4，比 SigLIP 2 的 63.1 低；bkl 35、bcc 40，都低於 50（`outputs/smoke/eg2-verify/text_auroc.json`，沒算信賴區間）。

在 GPU 上用參考的 `SentenceTransformer.encode` 算影像向量，預算 280 每秒 9.9 張，70 每秒 52 張（batch 16，float32，沒有梯度）。CPU 上預算 280 每秒 0.3 張。`enable` 從 `args.text_backbone` 決定要不要建第二個 encoder，所以介面沒變。

#### 可微分的影像路徑

文字項用 `src/dermadrift/embeddinggemma2.py` 的 `EmbeddingGemma2Image`。預設預算 70、bf16。結論：

- 和參考的 `encode` 一致，梯度傳得回像素，記憶體放得下。
- 太慢：100 個 view 每步約 3.7 秒，是 MoCo-v3 drifting（約 0.17 秒）的 20 倍以上。10,000 步一個類別約 11 小時，7 類約 75 小時。照現在的設定，實驗 6 在截止日前跑不完。

做法：

- 輸入和官方 extractor 一樣，是 [0, 1] 的 RGB，[N, 3, H, W]。輸出是長度 1 的 768 維向量，float32。
- 影像處理器的步驟改用 torch 運算：bicubic 放大（和 torchvision 同一個 kernel，`antialias=True`）、clamp 到 [0, 1]、切 16 px 的 patch、算 (x, y) 位置。token 序列是 `[bos, boi, image × n, eoi, eos]`。
- 模型本身用 transformers 的 `EmbeddingGemma2Model.forward`，最後對全部 token 取平均再正規化，和 `encode` 相同。
- 參數全部凍結。forward 自己設精度，蓋掉官方迴圈的 fp16 autocast。fp16 沒有測。
- 不補 padding patch。模型會遮掉 padding，實測有沒有補，結果的 cosine 是 0.9999999。

224 px 的 view 在各預算下：

| 預算 | 放大到 | patch | soft token |
|---|---|---|---|
| 70 | 384 px | 24 × 24 | 64 |
| 140 | 528 px | 33 × 33 | 121 |
| 280 | 768 px | 48 × 48 | 256 |
| 560 | 1104 px | 69 × 69 | 529 |
| 1120 | 1584 px | 99 × 99 | 1089 |

檢查（`outputs/smoke/eg2-gate/`，`gate.py`，結果在 `gpu.json`）：

和 `encode` 的 cosine，val 每類 3 張共 21 張，GPU：

| 預算 | float32 最小 / 平均 | bf16 最小 / 平均 | 不同影像之間的平均 / 最大 |
|---|---|---|---|
| 70 | 0.9961 / 0.9987 | 0.9957 / 0.9985 | 0.902 / 0.959 |
| 140 | 0.9989 / 0.9994 | 0.9988 / 0.9994 | 0.900 / 0.962 |
| 280 | 0.9995 / 0.9997 | 0.9994 / 0.9997 | 0.898 / 0.966 |

- 差距來自 resize：參考路徑在 uint8 上縮放再取整，這裡在浮點上縮放。patch 最大差 0.0043，平均差 0.0011（約 1/255 的取整誤差）。位置和 token 序列完全相同。
- 把參考路徑的 patch 直接送進同一個模型，cosine 是 0.9999999，所以模型呼叫和 pooling 沒有差。

梯度：在 fp16 autocast 裡、loss 乘 2^16、分塊加 checkpoint，和 `text_term` 的呼叫方式相同。float32 和 bf16 的梯度都有限、每個像素都不是 0，模型參數沒有梯度。兩者的梯度方向 cosine 在 GPU 上是 0.93，CPU 上是 0.35（各只有 2 張圖、4 個 view，文字向量是隨機的）。bf16 的 embedding 和 float32 幾乎一樣（和 `encode` 的 cosine 最多低 0.0004）。要保險可以改用 float32：預算 70 每次 5 個是 5.5 GB、7.2 秒。

另外的檢查（`outputs/smoke/eg2-verify/`，`verify.py`，結果在 `gpu.json`）：

- 和 `encode` 的 cosine，換一批沒用過的影像（train 每類 2 張、3 張 DINOv3 合成影像、2 張雜訊圖，共 19 張）：預算 70 bf16 最小 0.9967，float32 最小 0.9974，預算 280 最小 0.9991。每張圖和自己參考向量的 cosine 都高於和其他圖的最高值。
- 梯度用有限差分驗證（float32）：隨機方向的方向導數 1.68e-4，解析值 1.70e-4；梯度方向在步長 0.001 時 0.286，解析值 0.291。
- bf16 和 float32 的梯度方向，各用 10 張合成影像、20 個官方增強的 view 和該類別自己的描述：nv 0.85，df 0.94；單張圖最低 0.69。
- 從雜訊圖往一句類別名文字走 20 步（Adam，每步 10 個 view）：目標 cosine 在可微分路徑和 `encode` 上都升高約 0.08 到 0.12，bf16 和 float32 升幅相近。其他類別的 cosine 也升高差不多的量（類別 4 的目標升幅略小於其他類別的平均，類別 3 略大），float32 和 SigLIP 2 用同樣做法也一樣（`siglip2_control.json`）。這個測試（雜訊圖、彼此很像的類別名文字、20 步）看不出類別專一性，兩個 encoder 都看不出。

速度和記憶體：一步 100 個 view（10 張 × 10 個增強），224 px，forward 加 backward，每次 `--text_chunk_views` 個 view。記憶體是 `torch.cuda.max_memory_allocated`，含 EmbeddingGemma 2 的權重 1.7 GB，不含 MoCo-v3。量的時候 GPU 上還有別人的工作，秒數可能偏高。

| 預算 | 精度 | 每次 5 個 | 每次 10 個 | 每次 25 個 |
|---|---|---|---|---|
| 70 | bf16 | 5.2 秒、4.8 GB | 3.7 秒、7.2 GB | 3.0 秒、14.5 GB |
| 70 | float32 | 7.2 秒、5.5 GB | 6.9 秒、9.2 GB | 6.5 秒、20.2 GB |
| 140 | bf16 | 8.6 秒、7.0 GB | 7.3 秒、11.5 GB | 記憶體不足 |
| 140 | float32 | 15.4 秒、8.8 GB | 14.3 秒、15.7 GB | 記憶體不足 |
| 280 | bf16 | 16.2 秒、12.1 GB | 12.0 秒、21.7 GB | 記憶體不足 |
| 280 | float32 | 33 秒、16.6 GB | 記憶體不足 | 記憶體不足 |

預算 70、bf16 每次 50 個就記憶體不足，100 個沒有在乾淨的條件下量（第一次執行時 GPU 上還留著前面檢查的模型，那次的速度數字不算）。

選預算 70、bf16 的理由：

- 只有預算 70 能在 9 GB 內、每步 4 秒內跑完。預算 280 最小的設定也要 12.1 GB、16 秒。
- 兩個 encoder 的峰值大致相加。另一條工作線在 df 上一起跑過（`outputs/smoke/mocov3-text-eg2-df-chunk25`，預算 70、bf16、每次 25 個、20 步）：峰值 19,484 MiB，相加的估計是 5,238 + 14,507 = 19,745 MiB。
- MoCo-v3 在最大類別 nv 的峰值是 10.9 GB。加上預算 70 每次 10 個的 7.2 GB 約 18 GB。實跑 nv（`--text_chunk_views 10`，20 步，`outputs/smoke/eg2-verify-nv`）的峰值是 14,892 MiB，比相加的估計低。
- 代價：預算 70 的線性探針是 58.0（280 是 68.6），文字 AUROC 低 5 到 9 點。

`configs/dermamnist_mocov3_text_eg2_desc.args` 現在是 `--text_chunk_views 10`（nv 每次 25 個沒實測，相加的估計超過 24 GB）。這個設定照樣是 100 個 view，一類約 10 小時，截止前跑不完。

每步只送 10 個 view（每張圖 1 個）實測過，見上面文字項一節的短測試：nv 每 100 步 46 秒，一類約 77 分，df 約 66 分，峰值 17.5 GB 以內。要用這個設定，先裝 `outputs/smoke/eg2-joint/text_views.patch`（`distill.py`、`text_term.py` 和兩個設定檔：EmbeddingGemma 2 的設定檔把 `--text_chunk_views 10` 換成 `--text_views 10`，SigLIP 2 的加 `--text_views 10`）。
