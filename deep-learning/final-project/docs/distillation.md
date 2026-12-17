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

最大類別 nv 有 4,693 張真實影像，記憶體峰值 13.7 GB（`torch.cuda.max_memory_allocated`，300 步的短測試），ImageNette 一類是 7.4 GB。nv 放不進 nptu 的 11 GB 上限。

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

圖文 encoder 用官方內建的 SigLIP 2（`google/siglip2-base-patch16-224`）。

- SigLIP 2 的整張圖向量是 `pooler_output`，可以直接和文字向量比 cosine 相似度。
- 官方的 `cls_grid` 模式把這個向量放在每張圖的第 0 個位置，後面接所有 patch 的特徵。所以文字項不用多跑一次 encoder。
- SigLIP 2 的文字端最多 64 個 token，描述要短。

文字特徵由 `src/dermadrift/text_features.py` 事先算好存檔：

```
{"model": str, "texts": list[str], "labels": Tensor[N], "features": Tensor[N, C]}
```

`labels` 是每筆文字所屬的類別，`features` 已經正規化成長度 1。文字來源有四種：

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
