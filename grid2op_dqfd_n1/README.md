# DQfD 排序 + 預防性 N-1：bus36 加對手的電網拓撲／再調度控制

這個資料夾是我們在 RL2Grid bus36-MO-v0（`l2rpn_neurips_2020_track1_small`，有對手攻擊）上的最佳方法：

1. **DQfD**（Deep Q-learning from Demonstrations，[Hester et al., 2018](https://arxiv.org/abs/1704.03732)）：用專家示範加上 RL 訓練出一個 Q 網路，把數千種可能的「拓撲 × 再調度」組合排序，只挑前 15 個候選。
2. **模擬驗證**：用 grid2op 的 `obs.simulate` 試跑這 15 個候選，執行下一步 max ρ 最低的那個。
3. **預防性 N-1**（`n1p=0.70`）：電網還沒過載、但只要對手再切斷任一條可攻擊線路就會出事時，提前換成 N-1 最壞情況最小的候選。

> **規則提醒**：方法使用再調度動作，不在組上「208 個拓撲動作」的規則內，報告時要和純拓撲的方法分開。

## 結果（test，58 個情境，存活比例 = 撐過的步數 ÷ 8,062）

所有設定（snapshot、K、N-1 門檻）只在 val 上挑選，test 只跑 val 選出的設定。

| 方法 | test 存活比例 | 撐完整個情境 | 每步模擬數 |
|---|---|---|---|
| **DQfD + N-1（3 seed 平均）** | **0.638**（0.625／0.679／0.610） | 28／35／30 | 20.9 |
| DQfD（3 seed 平均） | 0.571（0.552／0.585／0.576） | 24／26／27 | 1.3 |
| PARL（NeurIPS 2020 Track 1 冠軍） | 0.555 | 21 | 1.6 |
| 再調度 expert（門檻 0.85） | 0.510 | 18 | 5.7 |
| RL2Grid 論文 bus36-MO-v0 最佳（PPO，Table 2） | 0.29 | – | – |

成對 bootstrap（逐情境相減，10,000 次，95% CI）：

- DQfD + N-1 − DQfD：**+0.067 [+0.022, +0.113]**
- DQfD + N-1 − PARL 冠軍：**+0.083 [+0.022, +0.153]**
- DQfD + N-1 − 再調度 expert：**+0.129 [+0.053, +0.209]**
- DQfD − 再調度 expert：+0.062 [+0.009, +0.120]

注意：RL2Grid 論文的數字和我們的協定（切分、對手種子、控制迴路）不同，只能定性比較；PARL 是在同一協定下由我們重跑的。

## 方法細節

### 環境與控制迴路

- 環境：`l2rpn_neurips_2020_track1_small`，LightSimBackend，`MAX_SUB_CHANGED = MAX_LINE_STATUS_CHANGED = 1`，內建 `WeightedRandomOpponent`。
- 切分：組員 repo 的 `splits/bus36-MO-v0.json`（460 train／58 val／58 test），每個情境的對手種子是 `crc32(情境名)`。
- 控制迴路（RL2Grid 的 `reconnect` 啟發式）：max ρ ≥ 0.85 時由 agent 決策；其餘時間跑「重連線路、還原變電站」的佇列。我們加了兩個選項：
  - `saferec`：重連或還原前先模擬，結果會 game over 或 max ρ ≥ 門檻就跳過。
  - `recocand`：把這些重連與還原動作也放進 agent 的候選。
- 動作：AsprinChina 的 208 個 `change_bus` 拓撲動作加 do-nothing（209 個），以及 43 個再調度選項（不動作；10 台可調度機組各自 ±ramp、±ramp/2，共 40 個；2 個 rdopt 協調再調度，滿 ramp 與半 ramp）。

### DQfD（`dqfd.py`）

- 分解式 Q：Q(s, t, r) = Q_t(s)[t] + Q_r(s)[r]，一個 MLP 輸出 209 + 43 維，取最大值時兩個頭可分開計算。
- 轉移 = 一次 agent 決策；獎勵 = 到下一次決策前存活的環境步數 ÷ 100（啟發式代勞的步數也算進去）；game over 為終止，情境結束為截斷（照常 bootstrap）。
- replay = 永久保留的示範資料（再調度 expert 在 460 個 train 情境上的決策）+ agent 自己的經驗，每個 batch 有 25% 來自示範。
- loss = double-DQN 1 步 TD + large-margin 監督損失（只對示範，每個頭各算，margin 0.8）+ L2。
- 先用示範預訓練 20k 次更新，再用 ε-greedy（0.2 → 0.02）訓練到 200 萬次決策，每 25 萬次存 snapshot。
- val 選出的 snapshot：seed 0 為 150 萬、seed 1 為 200 萬、seed 2 為 100 萬。

### 執行（`sweep.py`）

- `rl=5:MODEL`：Q 值前 5 個拓撲 × 前 3 個再調度 = 15 個候選，逐一模擬，選 max ρ 最低的；都不安全時退回完整的 expert 搜尋。
- `redisp`、`rdopt`：完整 expert 搜尋時也考慮單機再調度，以及用模擬量測敏感度的協調再調度。
- `n1p=0.70`：當 0.70 ≤ max ρ < 0.85、且不動作時失去任一條可攻擊線路會讓某條線過載，就在 15 個候選中挑 N-1 最壞情況最小、本身 ρ 低於門檻、且比不動作至少改善 0.02 的動作。

## 檔案

| 檔案 | 內容 |
|---|---|
| `b36.py` | 環境建立、動作載入、RL2Grid 的重連／還原啟發式、特徵與 BC 網路 |
| `sweep.py` | 評估主程式：expert、DQfD 排序（`rl=K`）、saferec／recocand、再調度、N-1（`n1p`）等所有選項 |
| `ppo_rd.py` | 分解式動作空間、再調度 expert、`RLNet`（讀取 DQfD snapshot） |
| `dqfd.py` | 收集示範資料與訓練 DQfD |
| `score36.py` | 依 L2RPN 2020 公式計算官方分數 |

## 執行方式

需求：Linux、Python 3.10+，套件見 `requirements.txt`。所有指令都在這個資料夾下執行。

```bash
pip install -r requirements.txt
export B36_SPLIT=/path/to/splits/bus36-MO-v0.json        # 組員 repo 的切分檔
export B36_ACTIONS=/path/to/bus36_asprin208_rl.npy        # 209 個拓撲動作（見下方「資料」）
export OMP_NUM_THREADS=1
N=8                                                       # worker 數

# 1. 示範資料（再調度 expert 在 460 個 train 情境上）-> results/rl/demos.npz
python dqfd.py demos $N
# 2. 訓練 DQfD（可續跑）-> results/rl/dqfd_s0/snap_*.pt
python dqfd.py train 0 $N 2000000
# 3. 在 val 上挑 snapshot
E=saferec,recocand,redisp,rdopt
for k in 0 500000 1000000 1500000 2000000; do python sweep.py rl=5:dqfd_s0/snap_$k.pt,$E val $N; done
# 4. test：DQfD 與 DQfD + N-1
python sweep.py rl=5:dqfd_s0/snap_1500000.pt,$E test $N
python sweep.py rl=5:dqfd_s0/snap_1500000.pt,n1p=0.70,$E test $N
# 結果表
python sweep.py summary
```

每個設定的結果寫在 `results/<設定名>_<val|test>.jsonl`，一個情境一行，可續跑。

## 資料

- **切分檔**：組員 repo [jcjhang/system-theory](https://github.com/jcjhang/system-theory/tree/main/final) 的 `splits/bus36-MO-v0.json`。
- **拓撲動作**：由 [Aspirin96/L2RPN_NIPS_2020_a_PPO_Solution](https://github.com/Aspirin96/L2RPN_NIPS_2020_a_PPO_Solution) 的 `submission/actions62.npy`、`actions146.npy` 取出 `change_bus` 部分，前面加上 do-nothing，存成 grid2op 動作向量（209 列）。
- **模型權重**：三個 seed 的 val-best DQfD snapshot 之後補上。

## 引用

- RL2Grid：環境定義、控制迴路與重連／還原啟發式。
- Hester et al., *Deep Q-learning from Demonstrations*, AAAI 2018。
- AsprinChina（Aspirin96）的 L2RPN NeurIPS 2020 動作集。
- 獎勵把啟發式代勞的步數算進去（macro reward），這個修正來自組員的發現。
