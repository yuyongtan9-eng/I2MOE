# EEG19 Region-I2MoE

这是面向当前协和癫痫数据的独立 I²MoE 实现。模型输入只选择原始 NPY 的 EEG 通道 `0..18`；不选择后续通道，也不构造 ECG 或 EMG。五个脑区作为五个模态，对应五个 Unique interaction experts，再加一个全局 Synergy expert 和一个全局 Redundancy expert，共 7 个专家。

代码参考 [I²MoE 官方仓库](https://github.com/Raina-Xin/I2MoE) 在 commit [`75b578e1f7ec20ebe990f6e6e5680b1a8860046f`](https://github.com/Raina-Xin/I2MoE/tree/75b578e1f7ec20ebe990f6e6e5680b1a8860046f) 的行为，以及 [ICML 2025 论文](https://proceedings.mlr.press/v267/xin25c.html)。没有直接复制上游训练工程；本目录针对 EEG、当前数据划分和可恢复训练重新实现。

## 架构

输入是 `[B,19,2000]`。先按时间做 `AvgPool1d(kernel=10,stride=10)` 得到 200 个时间点，再按五个脑区切分。每个脑区各有一套完整、可训练的 EfficientNetV2-S 编码器：

```text
[B,C_region,200]
-> [B,1,C_region,200]
-> bilinear resize 高度 C_region 到 32（时间宽度保持 200）
-> EfficientNetV2-S features [B,1280,1,7]
-> 逐时间位置 Linear(1280,128)
-> [B,7,128]
```

五套编码器均使用 torchvision `IMAGENET1K_V1` 初始化；RGB 首卷积权重沿输入通道取均值后改成单通道，与现有 EfficientNet EEG baseline 的 stem 适配方式一致，不额外做 ImageNet RGB mean/std 标准化。模型先构造一套编码器再 `deepcopy` 为五套，因此初始参数完全相同，但参数和 BatchNorm buffer 互不共享，训练时全部端到端更新。

脑区编码在 interaction experts 之外，每个样本只计算一次。这里忠实复现的是 I²MoE 的 interaction contract；EfficientNet 脑区输入适配、标准 PyTorch Transformer 和 `LayerNorm + Dropout + Linear` 分类头是 EEG-specific 改造，不是上游 fusion module 的逐层复制。

五个完整脑区 embedding 会同时送入以下 7 个独立、初值相同但参数不共享的 Transformer fusion experts：

1. `unique_frontal`
2. `unique_left_temporal`
3. `unique_right_temporal`
4. `unique_centro_parietal`
5. `unique_occipital`
6. `synergy`
7. `redundancy`

这里有一个容易误解但很重要的点：Unique 专家并不是只接收自己对应的脑区。忠实 I²MoE 中，7 个专家都接收全部 5 个脑区；不同角色由脑区随机替换后的 interaction loss 诱导形成。

外层 reweighting router 使用 5 个完整脑区 embedding：

```text
concat(region mean embeddings) -> MLP -> 7 logits -> temperature softmax
```

它输出 7 个 dense 权重，不做 top-k，也不加 outer gate balance/entropy loss。最终二分类 logits 是 7 个完整输入 expert logits 的加权和。

默认模型有 `103,695,157` 个可训练参数，其中五套脑区 EfficientNet 编码器共 `101,706,400`（每套 `20,341,280`），七个融合专家约 `1.906M`，router 为 `82,951`。训练时五套 EfficientNet 各编码一次；随后每个融合专家计算完整输入和 5 个单脑区扰动输入，因此每 batch 有 `7 × 6 = 42` 次轻量 fusion forward。推理只需五次脑区编码和七次完整 fusion forward。

脑区高度采用双线性缩放是已经固定的实现选择，不是待确认项。原因是五区分别只有 `5/3/3/6/2` 路，原单个 EEG19 baseline 的一次性 reflect padding 无法在 padding 大于或等于输入高度时使用。时间池化后的宽度 200 经 EfficientNetV2-S 自然变成 7，因此正式配置使用 7 个 token，不做 7→8 的人工扩张。

## 脑区和原始通道

所有索引都指向原始 NPY 的通道轴，loader 保持 `0..18` 原始顺序，避免对已经重排的数据再次套索引。

| 脑区 | 原始索引 | 通道 |
|---|---|---|
| 额区 | `0,1,2,3,16` | Fp1, Fp2, F3, F4, Fz |
| 左颞区 | `10,12,14` | F7, T3, T5 |
| 右颞区 | `11,13,15` | F8, T4, T6 |
| 中央-顶区 | `4,5,17,6,7,18` | C3, C4, Cz, P3, P4, Pz |
| 枕区 | `8,9` | O1, O2 |

启动时和单元测试都会检查：五组必须互斥，并且恰好覆盖 `0..18`。数据 loader 只要求 NPY 至少有 19 路，并以内存映射方式只复制 `0..18`；通道 `19..28` 不被选择、派生或送入模型。

## I²MoE interaction loss

对每个专家构造 6 个输出：完整输入 `y^(0)`，以及分别用标准正态随机 embedding 替换一个脑区后的 `y^(1)..y^(5)`。随机替换发生在脑区编码之后，并按官方实现对每个专家独立生成。

对于第 `i` 个 Unique expert：

```text
anchor   = 完整输入输出
negative = 替换脑区 i 后的输出
positive = 分别替换其他四个脑区后的输出
L_unique = 四个 TripletMarginLoss(margin=1, p=2) 的均值
```

Synergy expert 最小化完整输出与五个扰动输出的平均 cosine similarity；Redundancy expert 最小化平均 `1 - cosine similarity`。七项 interaction loss 等权平均：

```text
L_total = L_task + lambda_interaction * mean(5 unique + synergy + redundancy)
```

默认 `lambda_interaction=0.01`，参考论文医疗二分类 MIMIC 的量级。它不是 EEG 上已调好的结论，建议之后只在验证集上比较 `0.005/0.01/0.05`，并保留 `lambda=0` 消融。

模型输出 2 logits，而不是单个 sigmoid logit。原因是原论文在分类输出上计算 cosine interaction loss；单标量归一化后几乎只剩符号，会让 Synergy/Redundancy 损失退化。主任务默认使用与当前 EEG 协议对应的 2-class focal loss：正类 alpha `0.85`、gamma `2`。

## 默认训练协议

| 参数 | 默认值 |
|---|---:|
| 单卡 batch size | 32 |
| eval batch size | 32 |
| epochs | 20 |
| learning rate | 0.0005 |
| optimizer | AdamW |
| weight decay | 0.01 |
| AMP | 关闭（FP32） |
| seeds | 0, 1, 2, 3, 42 |
| 采样 | `match_cam`, 请求 580,000/epoch, 目标 0:1=30:1 |
| 实际样本 | 559,904/epoch，17,497 steps |
| 验证 | 每 epoch 完整 166,079 条 Val |
| 选模 | validation AUPRC 最高，平局取较晚 epoch |

每个 seed 是严格的单进程、单 GPU 训练。checkpoint 保存 model、AdamW、GradScaler、Python/NumPy/Torch/CUDA RNG 和完整语义配置；`resume.pt` 是唯一提交标记，中断后恢复到已提交 epoch 的完整状态。由于正式配置保留 `cudnn.benchmark=true`，这里不承诺跨中断 bitwise 一致。只有 1..20 epoch 指标各一条且连续，ledger/latest/resume/last/best 彼此一致后才写 `completed.json`。

受可用负类数限制，并在 batch 边界随机截去 2 条后，每轮实际负:正约为 `28.927–28.929:1`，不是严格 `30:1`；训练账本逐 epoch 记录真实两类数量。

## 环境与测试

当前机器可直接复用：

```bash
cd /home/czb-temp/I2MOE
/home/czb-temp/CAM-MoE/.venv/bin/python -m unittest discover -s tests -p 'test_*.py' -v
```

运行轻量单元测试（默认用 tiny encoder，不构造五套真实 EfficientNet，也不占用 GPU）：

```bash
cd /home/czb-temp/I2MOE
./run_tests.sh
```

`run_tests.sh` 不启动正式训练，也不会占用 GPU。

在正式训练前，可在一张空闲卡上做一次真实 NPY、完整五套 EfficientNet 的前向/反向与梯度检查；该命令检查后直接退出，不写正式结果：

```bash
cd /home/czb-temp/I2MOE
CUDA_VISIBLE_DEVICES=5 /home/czb-temp/CAM-MoE/.venv/bin/python \
  train_eeg19_i2moe.py --device cuda --smoke-test --preflight-samples 2
```

## 运行

单个 seed、单张卡：

```bash
cd /home/czb-temp/I2MOE
CUDA_VISIBLE_DEVICES=5 SEED=0 ./run_seed.sh
```

五个 seed 在一张卡上串行：

```bash
cd /home/czb-temp/I2MOE
GPUS="5" ./run_five_seeds.sh
```

五个 seed 在五张空闲卡上并行，每个 seed 仍只使用一张卡：

```bash
cd /home/czb-temp/I2MOE
GPUS="0 1 2 3 4" ./run_five_seeds.sh
```

放入 tmux 后台运行：

```bash
cd /home/czb-temp/I2MOE
GPUS="0 1 2 3 4" ./start_five_seeds.sh
```

正式 shell runner 锁定 epochs/batch/lr/weight decay/interaction weight、数据 manifest 和完整五 seed 集合；消融实验请直接调用 Python trainer 并使用独立输出根。启动器只把 `nvidia-smi pmon` 中 `type=C` 的计算进程视为占卡，不会把 Xorg 图形进程误判为训练；发现计算进程时默认拒绝启动，并对每张卡加协作锁。当前代码交付过程没有启动任何正式训练。

实时状态：

```bash
watch -n 30 /home/czb-temp/I2MOE/show_status.sh
```

结果默认写入：

```text
/mnt/storage_nvme1/czb-temp/I2MOE/eeg19_region_i2moe_effnetv2s_7expert_bs32_lr0.0005_e20/
├── seed0/
├── seed1/
├── seed2/
├── seed3/
├── seed42/
├── logs/
├── seed_results.csv
├── aggregate_results.json
└── sweep_completed.json
```

每个 seed 目录包含 `args.json`、`manifest_summary.json`、`run_summary.json`、`metrics.jsonl`、`latest_metrics.json`、`resume.pt`、`last_model.pt`、`best_auprc.pt` 和完成后的 `completed.json`。验证结果还记录 7 个专家各自的 AUPRC/AUROC，以及整体和正负类条件下的 7 个 interaction weights，供局部/全局解释。

手动汇总：

```bash
cd /home/czb-temp/I2MOE
./summarize_results.py
```

## 当前必须保留的限制

1. **通道映射已经确认。** 数据方已明确确认原始 NPY 的 `0=Fp1 ... 18=Pz` 顺序及五脑区分组；它也与现有 CAM-MoE 脑区配置一致。CSV/NPY 虽然没有独立 channel-name sidecar，但这不再是待确认项，训练固定使用该映射。
2. **沿用现有 Train/Val 划分。** Train/Val 没有相同文件路径；按 NPY 父目录推断有 3 个患者 ID 交叉：`DA00100H`、`DA00102G`、`DA00102H`。数据方已确认本实验接受该情况，因此默认继续使用原 split，并把审计事实写入 `manifest_summary.json`，不再把它当作启动阻塞项。
3. **CSV 保留 10 条重复路径行。** 它们均位于 Train、标签均为正类，没有跨 split 或标签冲突。默认保留是为了复现现有 baseline 的采样总体；若去重，所有对照方法也必须用同一 manifest 重跑。
4. **目前只有 Train/Val。** 选模和阈值扫描结果都只能称 validation result，不能当作无偏 test result。
5. **对照使用已修改的 EEG19 baseline。** 数据方已将 baseline 改为相同的原始通道 `0..18`。正式比较仍应核对 manifest、采样、batch、学习率、epoch、seed、FP32 和 best-AUPRC 选模规则一致，并同时报告参数量和计算量；本目录不会自动读取或认证外部 baseline 的完成状态。
6. **官方 output-level 二分类 interaction loss 有共同偏移旁路。** 对每个 view 的两个 logits 同时平移不会改变 softmax 分类概率，却会改变 Triplet/Cosine interaction loss，专家可能部分利用无分类意义的 common-mode。默认保留是为了忠实 I²MoE；若更重视机理解释，建议另做“独立多维 interaction projection + 分类头”的消融，而不是把它混入主复现。
