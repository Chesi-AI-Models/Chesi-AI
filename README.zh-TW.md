[简体中文](README.md) · [繁體中文](README.zh-TW.md) · [English](README.en.md)

# Chesi AI（澈思）

**從零訓練的中文人格化多模態小模型** · 自訓 tokenizer · 自訓基座 · Apache-2.0

> 一個獨立開發者從零開始的公開實驗：不用任何外部模型當基座，不用任何模型生成訓練語料，
> 全部程式碼、語料準入口徑與訓練日誌公開可查。

**模型權重已發布** → [![HuggingFace](https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-Chesi--AI--stage1-ffd21e)](https://huggingface.co/Chesi-AI-Models/Chesi-AI-stage1)
**新：中文基座 Chesi-0.65B-Base 已發布**（678,218,752 參數 · 32 層 · 單卡昇騰 910B · 190,833 步 · 純基座無 SFT）→ [模型卡](models/Chesi-0.65B/README.md) · [Hugging Face](https://huggingface.co/GanLin-AI-Models/Chesi-0.65B-Base) · [Release](https://github.com/Chesi-AI-Models/Chesi-AI/releases/tag/chesi-0.65b-base-20261225)
**贊助入口** → [![愛發電](https://img.shields.io/badge/%E7%88%B1%E5%8F%91%E7%94%B5-%E6%94%AF%E6%8C%81%E6%BE%88%E6%80%9D-946ce6)](https://afdian.com/a/chesiai) [![Ko-fi](https://img.shields.io/badge/Ko--fi-chesiai-FF5E5B)](https://ko-fi.com/chesiai)


---

## 這是什麼

澈思（Chesi）是一個**中文人格化**的多模態小模型。與常見的「在開源基座上做 LoRA」不同，
澈思的基座**從零預訓練**：自訓 tokenizer、自訓模型結構、自建訓練器、自管語料準入。

理由很直接：**人格核的出身必須是乾淨的。** 如果基座帶著別人的先驗、
如果人格數據是另一個模型生成的，那麼「這個模型是誰」這個問題永遠說不清楚。
我們選擇慢的那條路。

## Stage-1 已跑通並驗收（2026-10-23 實測）

從零預訓練的第一級（13.6M 參數級）的完整一次 full run，實測數據如下：

> ℹ️ 本級用的是**英文推理語料**（OpenThoughts3 + SmallThoughts，見下方語料說明）；中文基座語料走路線圖 Stage-2。

| 指標 | 實測值 | 口徑 / 判據 |
|---|---|---|
| 唯一參數 | **13,639,680** | 6 層 / d=384 / 8 頭 / seq 512，tied head 去重 |
| 訓練步數 | **20,000 步** | batch 4 · seq 512 · lr 6e-4 |
| 訓練耗時 | **26.1 分鐘** | 單張 RTX 4080，13 步/秒 |
| **eval loss** | **1.5618** | 判據 < 1.8 —— **首次達標** |
| 數值一致性 | 相對差 **1.85e-07** | 與獨立手寫參考實作（樸素注意力/LN/GELU/CE 迴圈）對比，閾 15% |
| 可再現性 | **bitwise 完全一致** | 同種子兩次執行，逐步損失逐位相同 |
| 收斂趨勢 | 首尾 **2.6436 → 1.3732**（降幅 48.1%） | 14 個視窗中僅 2 次回升，落在收斂雜訊地板上 |

![Stage-1 訓練損失曲線](docs/stage1_loss_curve.zh-TW.svg)

> **權重下載**：本模型的完整權重（safetensors，54.5 MB）+ tokenizer + 訓練歷史已發布到
> [HuggingFace · Chesi-AI-Models/Chesi-AI-stage1](https://huggingface.co/Chesi-AI-Models/Chesi-AI-stage1)。

> **圖注（兩個口徑，別混）**：曲線是**訓練期內記錄**的 eval（末點 **1.3694** @ step 20,000）；
> 上表的驗收 eval **1.5618** 是 `verify_stage1.py` 的**獨立複評**（32-block held-out）。
> 兩者口徑不同，但**都滿足 ≤1.8**。繪圖腳本 `scripts/plot_stage1_curve.py`（零依賴，純標準庫，可再現）。

> **誠實記錄**：嚴格的「每窗不增」判據在 full run 上微升 0.16%（落在收斂雜訊地板內），
> 因此我們同時保留**趨勢式**判據並雙判據並存，而不是把失敗藏起來。
> 詳見 `stage1/README.md` §4。

**訓練語料（Stage-1）**：英文推理語料（OpenThoughts3 1,200,000 行 + SmallThoughts 102,000 行，Apache-2.0），
在澈思路線裡只作推理增強組件；中文基座語料走 Stage-2。
**完整語料台賬（來源 / 授權 / 體量 / 準入等級 / 排除項）見 [`docs/CORPUS_LEDGER.md`](docs/CORPUS_LEDGER.md)。**

**Tokenizer**：自訓 v1.1，字元級雙檔 —— Stage 1 詞表 7,276 / 全量 11,387，
四大數據集往返一致性 100%。

**設備無關**：設備探測鏈 `cuda → npu → xpu → musa → cpu`；CPU 與 CUDA 通道在 bs=4 下曲線差 <0.4%（實測）。
⚠️ **本倉庫的 ChesiGPT 訓練器尚未在昇騰上實測**——device 鏈已就緒，實際驗證隨啟智社區三級冒煙進行。
（另：我們有一次**獨立的 Qwen2.5-7B LoRA 環境鏈路冒煙**已在 `Ascend910B2`（61.0 GB）上跑通，
用於驗證國產算力的容器啟動 / 算子可用 / checkpoint 落盤 / 推理鏈路，日誌 12 KB 留檔。
**該實驗與本倉庫的 ChesiGPT 無關**，用的是外部基座做環境驗證，不是澈思自研模型的訓練成果；
實驗產出（adapter）不進入任何澈思產品、不回流訓練。）

## 路線圖

| 階段 | 目標 | 狀態 |
|---|---|---|
| Stage-1 | 10M 級從零預訓練，驗證收斂與數值正確性 | ✅ 已驗收（見上表） |
| Stage-2 | **澈思-1B** 從零預訓練（中文基座語料為主） | 🔄 語料**已下載**（SkyPile-150B head 層 61GB / 39 分片），token 統計與準入審計進行中 |
| Stage-3 | 自訓基座 + 自有人格 SFT（目標 50 萬條；候選池 80.6 萬，配比與篩選待凍結） | ⏳ |
| Stage-4 | DPO / RL：情境感知誠實策略 | ⏳ |
| Stage-5 | 多模態：圖像生成 + 反臉模 + 無 AI 味 | ⏳ |

**三個硬指標**（可測，不是口號）：
1. **無提示詞自主七步思維鏈** —— **目標**：把七步推理結構**訓練進權重**，推理時不再拼提示詞模板。
   路徑：自有模型 STaR 自蒸餾（生成 → 答案過濾 → 再訓，用自己的模型當老師，不碰蒸餾禁令）。
   **現狀**：推理引擎仍是提示詞注入式（level≥2 拼接七步標題），隱式化待 Stage-2（1B）跑通後啟動。
2. **無 AI 味** —— 真人寫實金標 + 偏好對 DPO + 盲測 KPI
3. **反臉模** —— 跨種子 ArcFace 餘弦可測量上限，同一提示詞無限次生成不出現同一張臉

## 快速開始（再現 Stage-1）

完整步驟見 **[`docs/REPRODUCE.md`](docs/REPRODUCE.md)**：含語料獲取與授權確認、parquet→jsonl 轉換、
驗收口徑，以及「**哪些性質保證可再現、哪些絕對值會因語料不同而變**」的誠實邊界。

```bash
# 依赖：torch（CUDA 或 CPU 均可），其余为 Python 标准库
python stage1/train.py --corpus <你的语料路径> --steps 20000 --device cuda

# 四判据验收（②③④ 硬判据，① full run 才判定）
python stage1/verify_stage1.py --mode full
```

設備無關：沒有 CUDA 也能跑（`--device cpu`），只是慢。

## 數據準入原則（我們對自己也嚴格）

- **基座語料**：只用可商用的開源人類語料，按來源逐條登記授權與等級（License Ledger）
- **蒸餾禁令**：不允許用外部模型生成數據訓練自己的模型；外部模型僅作評測參照
- **SFT / 人格 / 七步鏈**：永遠純人工 + 自有模型 STaR 自產
- **誠實陳述**：所有數字帶口徑（樣本量 / 時間 / 來源）；未實測項明確標註「未實測」

## 目錄結構

```
Chesi-AI/
├── tokenizer/               # 自训 tokenizer v1.1（字符级双档 7,276 / 11,387，零依赖）
├── docs/                    # 复现指南 + 语料台账 + Stage-1 loss 曲线（SVG，可复现脚本）
├── scripts/                 # 绘图脚本（纯标准库）+ 同步工具
├── stage1/                  # 从零预训练训练器四件套（设备无关 + DDP + 断点续训）
│   ├── model.py             # ChesiGPT：6 层 / d=384 / 8 头 / seq 512
│   ├── data.py              # PackedCorpus：流式定长块
│   ├── train.py             # 训练循环（cuda→npu→xpu→musa→cpu）
│   ├── verify_stage1.py     # 四判据独立验收（朴素参考实现对照）
│   └── README.md            # 详细口径与实验记录
├── LICENSE                  # Apache-2.0
└── .github/FUNDING.yml      # 赞助入口
```

## 贊助

這個項目沒有公司、沒有團隊、沒有投資人，只有一個人的時間和一張顯卡。
你的贊助直接變成：**算力積分**（啟智社區，澈思-1B 預訓練預算）與**中文語料的清洗與評測**。

| 通道 | 入口 |
|---|---|
| 人民幣 | 愛發電（`https://afdian.com/a/chesiai`） |
| 美元 | Ko-fi（`https://ko-fi.com/chesiai`） |

每月會在贊助頁面同步訓練進展與 loss 曲線。

## 授權

程式碼與權重：**Apache-2.0**（見 `LICENSE`）。
第三方依賴與語料各自遵循其原始授權，清單在 `docs/` 中逐條登記。

## 致謝

- 所有贊助者 —— 名字會出現在 README 的「特別鳴謝」名單裡
- 啟智社區（OpenI）—— 提供國產算力與積分支持
- 每一個提 issue、提 PR、報 bug 的人

---

*如果這個方向對你有意義，歡迎 star、提 issue，或者直接贊助。*
