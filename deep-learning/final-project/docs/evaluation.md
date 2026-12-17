# 評估規約

## 為什麼自己寫評估 script

官方的 `src/evaluation/train_dc.py` 把資料集寫死成 ImageNette 和 ImageWoof，只報 top-1 準確率，而且要求每個類別的張數相同。DermaMNIST 的類別很不平衡，完整資料對照也過不了張數檢查。

所以 `src/dermadrift/evaluate.py` 自己寫主流程，元件從官方 import，訓練設定照抄官方：

- 模型是 `dc_utils.ResNet`，instance norm，從頭訓練。
- SGD，learning rate 0.01，momentum 0.9，weight decay 5e-4。learning rate 在 2/3 和 5/6 的 epoch 各乘 0.2。
- batch size 64，CutMix，資料增強用 `dc_utils.transform_imagenet(224)`。
- 訓練迴圈用 `train_dc.train_epoch`。
- epoch 數用 `train_dc.ipc_epoch`：每類 10 張是 2,000 個 epoch。

ImageNette 的重現仍然用官方的 `train_dc`，不用自己的 script。

## 資料切分

- 訓練：蒸餾影像、隨機挑選的影像，或全部訓練資料。
- 驗證集：比較不同設定、挑選設定時只看驗證集。
- 測試集：只用來報最後的數字，不用來挑設定。

## 指標

驗證集和測試集各輸出：

- accuracy：答對的比例。最大類別約佔三分之二，全部猜它也有約 67%，所以不能只看這個。
- balanced accuracy：每個類別各自的 recall 取平均，每個類別一樣重要。
- 每個類別的 recall：該類別的影像被答對的比例。
- confusion matrix。

報的是最後一個 epoch 的模型，和官方相同。

## 多 seed

每一組影像用 seed 42、43、44、45、46 各訓練一次，報平均和標準差（樣本標準差）。論文用 3 個 seed。

用 5 個的原因：同一個 seed 跑兩次，測試集的 balanced accuracy 就差約 2 個百分點（GPU 運算沒有決定性）。3 個 seed 的標準差會低估真正的變異。每類 10 張時一個 seed 約 130 秒。

所有指標的單位是百分比。

## 輸出

```
outputs/eval/<dataset>/<run>/seed<k>.json    單一 seed 的設定和指標
outputs/eval/<dataset>/<run>/summary.json    平均和標準差
```

比較表由 `src/dermadrift/results_table.py` 從這些 JSON 產生，不手抄數字。

## 對照

- 隨機挑選：從訓練集每類隨機挑 10 張，挑選的 seed 記在輸出裡。用挑選 seed 0、1、2 挑三組，每組各自評估，避免剛好挑到特別好或特別差的一組。
- 完整資料：用全部訓練資料，300 個 epoch（照官方依每類張數決定 epoch 數的規則）。一個 seed 約 27 分鐘，所以只跑 seed 42、43、44。
