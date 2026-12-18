# 專案目標與實驗順序

## 目標

論文 Dataset Distillation via Drifting 把每個類別的真實影像濃縮成 10 張合成影像。這個專案把它用在皮膚病灶影像 DermaMNIST 上，回答三個問題：

1. 不同的 encoder（DINOv3、MoCo-v3、SigLIP 2、CLIP、EmbeddingGemma 2）蒸餾出來的影像，哪個訓練出來的分類器比較好。
2. 加上文字項之後有沒有變好。影像的 drifting 用只看圖的 encoder（MoCo-v3），圖文 encoder 只負責文字項。
3. 文字項的圖文 encoder 用 EmbeddingGemma 2，和 SigLIP 2 比起來如何。這是使用者最想看的結果。

不訓練也不微調 encoder。

論文在 ImageNet-1k 上的結果是 MoCo-v3 27.0、DINOv3 21.3、SigLIP 2 14.9、CLIP 6.1：只看圖的 encoder 比圖文 encoder 好。

## 交付

截止日是 2026-12-20（星期日），要交報告、簡報、程式碼。

## 實驗順序

蒸餾在 RTX 3090 Ti 上實測每 1,000 步約 163 秒。官方設定是 10,000 步，一個類別約 28 分鐘。DermaMNIST 一組 7 類約 3.3 小時，ImageNette 一組 10 類約 4.7 小時。這兩個數字是單一類別的時間乘上類別數，還沒實跑。

時間不夠時從後面砍。

| 順序 | 實驗 | drifting 的 encoder | 文字項 | 用途 |
|---|---|---|---|---|
| 1 | ImageNette 重現 | DINOv3 | 無 | 確認蒸餾和評估流程和論文一致 |
| 2 | DermaMNIST 基準 | DINOv3 | 無 | encoder 比較 |
| 3 | DermaMNIST 基準 | SigLIP 2 | 無 | encoder 比較 |
| 4 | DermaMNIST 基準 | MoCo-v3 | 無 | encoder 比較，也是實驗 6、7 的對照 |
| 5 | 特徵分析 | 無（不蒸餾） | EmbeddingGemma 2 的影像特徵和文字特徵 | 不用蒸餾就能先知道 EmbeddingGemma 2 在皮膚鏡影像上的表現 |
| 6 | 文字項 | MoCo-v3 | EmbeddingGemma 2，逐張描述 | 主要結果 |
| 7 | 文字項 | MoCo-v3 | SigLIP 2，逐張描述 | 實驗 6 的對照 |
| 8 | DermaMNIST 基準 | EmbeddingGemma 2 | 無 | encoder 比較。要先決定用什麼代替 patch 特徵 |
| 9 | DermaMNIST 基準 | CLIP | 無 | encoder 比較 |
| 10 | 文字項，同一個 encoder 做兩件事 | SigLIP 2 | SigLIP 2，逐張描述和類別文字庫 | 已經跑的舊設計，當成附帶的比較 |
| 11 | MoCo-v3 基準換蒸餾 seed 重跑（`--seed 100`，輸出 `mocov3_noise_ipc10_seed100`；再用 `--seed 200` 跑第三次） | MoCo-v3 | 無 | 量蒸餾本身重跑一次會差多少，實驗 6、7 和基準的差距要和它比 |
| 12 | 文字權重遞減：和實驗 7 相同，加 `--text_decay_steps 10000`（權重從 1 線性降到 0），輸出 `mocov3_text_siglip2_desc_decay` | MoCo-v3 | SigLIP 2，逐張描述 | 文字只在前期引導，後期交給真實影像，分數會不會回到基準 |
| 13 | 實驗 7 換蒸餾 seed 重跑：加 `--seed 100`，輸出 `mocov3_text_siglip2_desc_seed100` | MoCo-v3 | SigLIP 2，逐張描述 | 文字對照組只跑過一次（40.84），重跑一次才知道它比基準低是不是雜訊 |
| 14 | 實驗 6 換蒸餾 seed 重跑：加 `--seed 100`，輸出 `mocov3_text_eg2_desc_seed100`。類別 3、6、0 在 GB10，其餘在本機 | MoCo-v3 | EmbeddingGemma 2，逐張描述 | 主實驗只跑過一次，重跑一次才有它自己的雜訊範圍 |
| 15 | 和實驗 7 相同，文字改用類別文字庫：`--text_features data/text/class_bank.pt`，輸出 `mocov3_text_siglip2_bank` | MoCo-v3 | SigLIP 2，類別文字庫 | 舊設計裡文字庫比沒有文字高 3.3 分，是唯一看到文字有幫助的地方；換成 MoCo-v3 drifting 後還成不成立 |
| 16 | 實驗 12 換蒸餾 seed 重跑：加 `--seed 100`，輸出 `mocov3_text_siglip2_desc_decay_seed100` | MoCo-v3 | SigLIP 2，逐張描述，權重遞減 | 權重遞減只跑過一次（42.75），重跑一次才知道「回到基準範圍」是不是雜訊 |
| 17 | 實驗 15 換蒸餾 seed 重跑：加 `--seed 100`，輸出 `mocov3_text_siglip2_bank_seed100` | MoCo-v3 | SigLIP 2，類別文字庫 | 讓每一個文字項的組都有兩次蒸餾，表格裡的比較基礎一致 |
| 18 | 類別吸引項 | 依結果決定 | 無 | 有時間才跑 |

狀態（2026-12-19）：實驗 1 到 7、9 到 17 都已蒸餾並評估完。實驗 8 和 18 沒有跑。

EmbeddingGemma 2 在 2026-12-18 通過檢查：自己的張量路徑和官方 `encode` 的 cosine 不低於 0.995，梯度能傳回像素。但它很慢：100 個 view 全部算文字項，一步約 3.7 秒，一個類別約 10 小時。所以實驗 6 和 7 用同一組縮減設定：

- 每一步只拿 100 個 view 的前 10 個（每張合成影像一個 view）算文字項，10,000 步都算，權重固定 1.0。
- EmbeddingGemma 2 的 vision token 預算用 140。驗證集上 210 筆試跑描述的 AUROC 在預算 70、140、280 分別是 59.9、63.1、68.6，SigLIP 2 是 61.5。全部 7,007 筆描述在預算 280 是 63.8，SigLIP 2 是 63.1；預算 140 沒量過。280 是模型預設值，但 7 類跑不完。
- 實驗 6 分三台機器跑：類別 0、1、3、5、6 在本機（RTX 3090 Ti），類別 2 在 Colab L4，類別 4 在 GB10（`docs/compute.md`）。實驗 7 的 6 個小類別在 nptu 跑，類別 5 在本機。
- 不同機器不是同一條軌跡。同一個 seed、MoCo-v3 類別 3、300 步：同機器重跑的像素差最大 1/255；GB10 對本機最大 83、平均 12.5，約是換 seed（平均 45.2）的四分之一。差異來自數值捨入，程式、權重、資料的 checksum 都相同。Colab 和 nptu 沒有量過，應該是同一類差異。
- 所以各組之間的比較，要用實驗 11 的重跑差距當雜訊範圍，不能當成逐像素可重現的結果。報告列出每一組每個類別在哪台機器跑。

已知的限制：兩個 encoder 的 cosine 起點差很多（EmbeddingGemma 2 約 0.66，SigLIP 2 約 0.15），同樣的權重拉的力道不一樣。短測試裡文字項權重接近 0 時 cosine 也會上升，所以 cosine 上升不能當成文字項有效的證據，要看評估結果。

EmbeddingGemma 2 用另一個環境（見 [upstream.md](upstream.md)）。同一個 seed 的 300 步短測試確認過：兩個環境跑出來的 MoCo-v3 影像最大差 1/255，和同一個環境重跑兩次的差異相同，所以實驗 6 可以和主環境的 MoCo-v3 基準比。

每一組蒸餾影像都跑同一套評估（見 [evaluation.md](evaluation.md)）。另外有兩個對照：從訓練集每類隨機挑 10 張，以及用全部訓練資料。

DermaMNIST 的實驗全部用同一組蒸餾設定，才能互相比較。設定由「DermaMNIST 蒸餾設定檔」這個項目決定。

## 和論文不同的地方

- 論文每類約 1,300 張真實影像。DermaMNIST 最大的類別約佔訓練集三分之二，最小的類別不到一百張。
- 論文每一步都用該類別的全部真實影像，沒有抽 batch。類別之間互不影響，所以可以一次只蒸餾一個類別，分散到不同機器跑。
