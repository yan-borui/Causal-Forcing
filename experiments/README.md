# Causal Forcing 长视频实验

`main` 对应复现使用的 [Causal Forcing 上游提交](https://github.com/thu-ml/Causal-Forcing/tree/52c39015bcb307da785b476822aefce4488ea342)。`ybr` 的实验使用同一份五秒生成器权重，比较普通滑窗、Deep Forcing 及加入帧多样性和单帧限额后的 30 秒生成结果。

| 实验 | 记录 |
|---|---|
| 原论文复现 | [运行条件与逐提示词结果](复现记录.md) |
| 同权重滑窗与官方长视频权重 | [五种方法配对比较](official-long/对照结果.md) |
| 帧级多样性 | [分段诊断](segment-diagnostic/分段诊断.md) |
| 单帧限额与 15%、50% 系数对照 | [方法、结果、复现入口](quota-study/对照实验.md) |
| 乘法调制 | [分数与失败案例](multiplicative-diagnostic/结果.md) |
| 30 层缓存分析 | [逐层体检](attention-audit/体检结果.md) |
| 层段缩容与固定总预算重分配 | [分配配置](layer-budget-study/allocations-B.json) · [三时段配对差](layer-budget-study/output/paired-differences.csv) |
| 分层限额与注意力候选池 | [筛选实现](hybrid-study/hybrid.py) · [第一种子配对差](hybrid-study/paired-seed1.csv) · [复验名单](hybrid-study/winners.json) |
| 缓存覆盖、动作与图文核查 | [缓存统计](cache-analysis/quota_effects.py) · [可见性编码](heldout-eval/visibility/ratings.csv) · [图文配对差](heldout-eval/text-match/paired.csv) |
| 独立集四种方法 | [20 条提示词与种子](heldout-eval/prompts_heldout.json) · [原始分数](heldout-eval/output/scores/) · [配对差](heldout-eval/output/paired-differences.csv) |
| 独立集无上限融合对照 | [生成与评分](heldout-eval/quota-ablation/run_arm.py) · [原始分数](heldout-eval/quota-ablation/output/scores/) · [三区间配对差](heldout-eval/quota-ablation/output/paired-differences.csv) |

从仓库根目录运行下列命令，可以用归档评分重建主表、补充实验和配对区间。CPU 复算依赖 NumPy 和 pandas。环境、权重来源和 GPU 重跑方法见[复现说明](course-reproduction/使用说明.md)。

```bash
cd experiments
python course-reproduction/reproduce.py
```

各实验目录保存逐视频分数和运行记录。按提示词编号和种子在[视频归档索引](video-archives.csv)中查找压缩包，从[实验数据 Release](https://github.com/yan-borui/Causal-Forcing/releases/tag/experiment-data)下载并解压到 `experiments/`，即可恢复索引中列出的视频和潜在帧路径。仓库内也可直接查看[层段缩容样片](layer-budget-study/output/videos/)和[分层限额样片](hybrid-study/output/videos/086-hybrid_mid_deep.mp4)。
