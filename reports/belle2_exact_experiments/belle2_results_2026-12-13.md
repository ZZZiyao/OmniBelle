# Belle II TOP π/K 识别实验汇总

截至 2026 年 12 月 13 日，固定运动学测试集上的最佳结果是 **small OmniLearned 从零训练、K=1，K 误识率 20.90%，AUC 0.9307，准确率 85.26%**。在 90% pion 效率下，K 误识率比 TOP likelihood 低 13.01 个百分点，比 ParT 1.24M 40 轮参考值低 4.68 个百分点。12 月的新网格目前最好的验证结果是 **21.63%**，来自 Lion 从零训练、K=3。

[逐配置总表](belle2_results_2026-12-13.csv) 共 148 行，涵盖历史精确切选测试结果 73 条、新网格验证结果 47 条、18 个无验证指标的排除配置、5 条主要参考曲线及 5 条归档记录。相同配置名的不同训练阶段各占一行。CSV 中比率用 0–1 小数，空白表示源文件没有对应字段。

## 样本与指标

- 固定运动学点为 p = 3 GeV/c、θ = 60°、φ = 20°。选取 5–70 ns 内的 hit，保留 17–41 个 hit 的轨迹。按源文件划分后，训练、验证、测试分别有 1,238,483、155,033、154,715 条轨迹。测试集有 76,990 条 pion 和 77,725 条 kaon。[预处理说明](../../TOP_PART_EXACT_README.md)
- 主指标是保留 90% 真 pion 时，被误判成 pion 的真 kaon 比例。OmniLearned accuracy 使用 argmax，TOP accuracy 使用 ΔlogL 的符号。ParT 参考 ROC 报告同样的测试事件数，手头的文件没有逐事件分数，无法校验事件对齐或计算 accuracy。[评估来源](sources.json) · [参考 ROC](../../roc_summary.csv)

## 测试集结果

| 模型或参考 | K 误识率 ↓ | ROC AUC ↑ | Accuracy ↑ |
| --- | ---: | ---: | ---: |
| OmniLearned small scratch，K=1，100 轮 | **20.90%** | **0.9307** | **85.26%** |
| OmniLearned small scratch，K=5，100 轮 | 21.74% | 0.9281 | 85.03% |
| OmniLearned 最佳 small fine-tune，K=16 | 22.08% | 0.9273 | 84.88% |
| ParT 1.24M，40 轮 | 25.58% | 0.9168 | — |
| ParT 1.24M，20 轮 | 27.36% | 0.9108 | — |
| ParT + TOP likelihood，1.24M，20 轮 | 27.84% | 0.9069 | — |
| TOP likelihood | 33.91% | 0.8684 | 79.77% |
| ParT 619k，20 轮 | 34.70% | 0.8833 | — |

| 历史实验组 | 评估数 | 组内最佳配置 | K 误识率 ↓ |
| --- | ---: | --- | ---: |
| 初版 lite LR 扫描 | 15 | Scratch，LR 1e-4 | 22.91% |
| Lite LR 扫描，100 轮 | 17 | Scratch，LR 1e-4 | 22.18% |
| 模型尺寸对照 | 2 | Small scratch，K=5 | 21.74% |
| Scratch interaction 与 K 扫描 | 10 | Small scratch，K=1 | 20.90% |
| 第一版 small fine-tune K 扫描 | 9 | K=1，LR 5e-5，factor 6 | 34.65% |
| Small fine-tune LR 扫描 | 10 | K=5，LR 2e-5，factor 2 | 22.11% |
| Small fine-tune interaction 与 K 扫描 | 8 | K=16，LR 2e-5，factor 2 | 22.08% |
| 最佳 K 的 local-off 对照 | 2 | Scratch，K=1 | 21.95% |

- 历史 scratch 对照中，K=1 的 20.90% 优于 K=5 的 21.74% 和 K=16 的 21.85%。Fine-tune 的 K=5 和 K=16 只差 0.03 个百分点。Lite 从初版延长到 100 轮后，最佳 scratch 由 22.91% 降至 22.18%。[73 条测试评估](all_model_metrics.csv) · [详细报告](belle2_exact_experiment_detailed.pdf)
- 对照中开启 global interaction 让 scratch K=5 的 K 误识率下降 1.41 个百分点。开启 local pair features 让 scratch K=1 下降 1.05 个百分点、fine-tune K=16 下降 2.49 个百分点。在 TOP likelihood 最难判的子组，三项降幅分别为 2.23、1.61 和 4.16 个百分点。子组沿用全测试集设定的阈值。[配对指标](../belle2_exact_interpretability/paired_event_summary.csv) · [子组指标](../belle2_exact_interpretability/subgroup_metrics.csv)
- 归档 teacher 实验的 batch 与 interactive scratch 分别为 23.03% 和 22.40%，对应 fine-tune 分别为 32.94% 和 90.00%。Interactive fine-tune 的分数为常数，AUC 为 0.5000。另有 5–60 ns 近似样本，156,039 条轨迹上的 TOP 误识率为 33.93%。[归档指标与来源](belle2_results_2026-12-13.csv)

## 100 轮优化器网格与后续消融

同一验证集上，47 个配置有 ROC 指标。Adam OneCycle 和 Ranger 的 18 个配置列在网格排除清单中，其中 4 个 Ranger 配置留有 checkpoint。两组最近的 Slurm 作业 `63109688` 和 `63109864` 正常退出，6 个配置均完成训练和验证。网格另有 40 轮和 60 轮的提交记录，两个目录均无 `runs` 或 `predictions` 产物。

| 验证组内最佳 | 配置 | K 误识率 ↓ | ROC AUC ↑ | 最佳验证 loss ↓ |
| --- | --- | ---: | ---: | ---: |
| Lion scratch | Cosine，LR 2e-4，warmup 5，K=3，global/local 均开 | **21.63%** | 0.9285 | 0.34138 |
| Lion fine-tune | Cosine，LR 2e-5，factor 2，K=16，global 关、local 开 | **21.80%** | 0.9287 | 0.34024 |
| Adam scratch | Cosine，LR 6e-4，无 warmup，K=5 | 24.16% | 0.9203 | 0.35995 |
| Adam fine-tune | Cosine，LR 1e-4，factor 3，K=5 | 23.19% | 0.9240 | 0.35096 |

在 global/local 均开的 Lion K 扫描里，scratch 的 K=3 最好，K=5 为 21.89%。Fine-tune 的 K=16 最好，为 22.00%，K=5 为 22.05%。完整的 LR、warmup、K 和 interaction 扫描见逐配置总表。

### 匹配的 scratch Lion K=3 消融

| Global | Local | 原版几何 K 误识率 ↓ | XY distance K 误识率 ↓ |
| --- | --- | ---: | ---: |
| 开 | 开 | **21.63%** | 24.34% |
| 开 | 关 | 22.79% | **22.96%** |
| 关 | 开 | 23.93% | 23.36% |
| 关 | 关 | — | 28.09% |

只用 XY distance 的全开配置比全开原版几何高 2.71 个百分点。XY 组内 global-only 表现最好，双关最差。XY 版本仍保留 hit token 的时间输入。变化发生在 pairwise 特征和局部分支的选邻域方式。Fine-tune 的 `K=5` 和 `K=16` XY 全开分别为 22.32% 和 23.35%，各自的原版几何全开对照为 22.05% 和 22.00%。[逐配置验证指标](belle2_results_2026-12-13.csv) · [XY 实现](../../belle2_xy_interaction.py)

新网格使用验证集筛选，现有产物尚未给出这批配置的对齐测试分数。历史对照以单 seed、单运动学点为主，K 扫描和子组差异属于该样本上的描述性结果。
