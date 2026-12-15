# Second Meeting · V21 算术推理优化

本目录是独立版本，基于 First Meeting 的 13 个 Python 脚本整理。主入口是 `v21_train.py` 和 `v21_predict.py`，不依赖旧目录里的 Python 文件。代码注释和 docstring 使用英文。未运行训练、评估、推理或单元测试，文中所有参数均为实验设计，不代表实测收益。

## 先准备文件

使用 Python 3.10 或更高版本，在单张 CUDA GPU 环境安装匹配的 PyTorch，再进入本目录安装其余依赖。

```powershell
python -m pip install -r requirements.txt
```

| 文件或目录 | 使用场景 | 要求 |
|---|---|---|
| `data/train.csv` | 训练 | 原始训练集，含 id、expression、difficulty、answer。沿用 V9 的 SHA-256 校验，兼容 CRLF |
| `data/validation.csv` | 选优和验证 | 同样四列，ID 唯一且与训练集不重叠 |
| `data/test.csv` | 仅测试预测 | 至少包含 id、expression。忽略任何答案列 |
| `results/v20_product_curriculum40/screened/checkpoint-20` | 可选的 V20 起点 | 需有 adapter_model.safetensors、adapter_config.json 和 v2_config.json |

原 ZIP 不含 CSV 或模型权重。基础模型沿用 `Qwen/Qwen2.5-0.5B-Instruct`，首次加载需要网络或本地模型缓存。命令中的路径均相对于当前工作目录。三个训练示例任选其一，每次使用新输出目录。

## 训练与预测

**已有原版 V20 权重**时，用下列命令保留原有 SHA-256 校验。

```powershell
python v21_train.py --data-dir data --init results/v20_product_curriculum40/screened/checkpoint-20 --verify-v20 --output results/v21
```

**没有旧权重**时，用全部官方训练行建立一个新的 mixed LoRA 起点，默认 450 步、学习率 2e-5，再做同样的 40 步定向训练。此起点不等价于复现 V15 或 V20。

```powershell
python v21_train.py --data-dir data --bootstrap --output results/v21
```

**对照实验**可从兼容的 V15、V20 或其他 V9 格式的 scratch GRPO 适配器开始。仅原始指定的 V20 权重使用 `--verify-v20`。以下示例沿用 V20 实验的 V15 起点。

```powershell
python v21_train.py --data-dir data --init results/v15_mixed120/adapter --ablation --output results/v21_compare
```

**预测**时将 `--run` 指向实际训练输出目录。也可用 `--adapter` 显式指定兼容的适配器。输出保留原始行序和 `id,answer` 两列，另存 JSONL 原始回答。不会覆盖已有输出。

```powershell
python v21_predict.py --run results/v21 --data-dir data --data validation.csv --output predictions/validation.csv
python v21_predict.py --run results/v21 --data-dir data --data test.csv --output predictions/test.csv
```

## 优化思路

1. **基于多次作答差异选题**。V20 截取前 24 个满足首行乘积条件的混合组。V21 从训练集抽取候选题，每题采样 4 次，剔除未生成 EOS 的回答。设总采样数为 n，完成数为 m，答对数为 h。排序分数为 `2h(m-h)/(n(n-1)) + 0.5 × Var(reward) × m/n`。第一项优先选同一道题有对有错的情况，第二项帮助区分同样答错但过程质量不同的情况。排序不使用验证或测试标签。
2. **保留基础题覆盖**。默认 40 步，每步 2 题，选 80 个不同训练 ID。计划分配 32 道先乘后减、16 道先乘后加，其余从非目标题中按简单 10、中等 12、困难 10 分配。每类目标题至少四分之一保持随机。样本不足会重分配名额，没有区分信号时自动回到随机计划。要求训练行数至少为步数的两倍。
3. **奖励可验证的步骤**。对 `a*b-c` 和 `c+a*b`，从原题与官方答案校验直接乘积，或检查两位数拆分后的两个部分积、相加和最终加减。只给连续匹配的步骤计分，重复写等式不累计。别的题型只看最终答案，不额外生成训练标签。无效格式为 0，合法错答基础分为 0.02，正确答案为 1.00。过程加分取最深匹配级别的 0、0.03、0.06、0.10 或 0.15。完整链要求最终答案也正确，所以错答最高 0.12。
4. **验证集选优**。固定 V9 提示词、128 个生成 token 上限、确定性单次解码和原始 FINAL 解析器。先按验证正确题数排序，再比较无效数和截断数，全部相同保留先评估的模型。起点参与选优，移除原有 280 题门槛。预测不会调用算术求解器替换模型输出。

例如，题目 `12*34-8` 的回答若依次写出 `12*30=360`、`12*4=48`、`360+48=408`、`408-8=400` 和单独一行 `FINAL: 400`，按规则为 1.15。若只写正确的最终答案则为 1.00。这里是规则示例。

## 如何看对照结果

| 实验组 | 选题方式 | 奖励函数 |
|---|---|---|
| random_v20 | 分层随机 | 原版 product_reward |
| adaptive_v20 | 按探测结果排序 | 原版 product_reward |
| random_chain | 分层随机 | V21 过程奖励 |
| adaptive_chain | 按探测结果排序 | V21 过程奖励，默认组 |

各组从同一起点独立训练，固定种子、题型配额和训练预算。旧奖励对照组使用新版分层配额，并非完整复刻 V20 的截取策略。若两套题单完全相同，同一奖励下只训练一次。先在同一步数比较只改变一个因素的两组，再查看最佳检查点。多次在验证集选优可能带来选择偏差，不能把验证集涨幅当成测试集结论。

训练后查看 `summary.md` 的分组准确率与新增、丢失的正确题数。`comparison.json` 记录起点、各检查点、最佳权重摘要以及首行乘积、完整链计数。`probe.json` 和 `train_plan.json` 可追溯每题探测结果和最终训练 ID。`best/` 导出选中权重及配置，即使起点胜出也能使用同一个预测命令。

## 文件对应关系

| First Meeting | Second Meeting |
|---|---|
| experiment.py、arithmetic_v7.py、arithmetic_v9.py | v21_core.py 保留模型、适配器上限、数据哈希和 V9 提示词。V7 权重须先转成兼容格式 |
| reward.py、reward_extra.py | reward.py 原样保留。新版不按数值距离给错答奖励 |
| v10_focus.py、v11_finish.py、v12_mul_sub.py、v13_product.py | v21_reward.py 统一处理两类算式和严格结尾 |
| v15_mixed.py、v16_product_gap.py、v20_product_curriculum.py | v21_curriculum.py、v21_train.py 整合抽样和检查点对比。v20_reward.py 提供原奖励对照 |
| v20_predict.py | v21_predict.py 保留确定性输出，支持校验原 V20 或本次选优的权重 |

`test_v21.py` 提供无需 GPU 和数据集的可选测试用例。可在本目录用 `python -m unittest -v test_v21` 单独检查规则。
