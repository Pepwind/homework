# CIFAR-10 轻量 CNN 的图像退化鲁棒性

以 CS231N Assignment 2 本地 CIFAR-10 为基础，比较四种训练策略对图像退化的影响。主指标是训练未见的运动模糊与低亮度各三个等级的平均准确率。

| 组别 | 训练策略 |
| --- | --- |
| A | 随机裁剪和水平翻转 |
| B | A + 对每批约一半图像施加高斯噪声 |
| C | A + 对每批约一半图像施加高斯模糊 |
| D | A + 对每批约一半图像施加退化，其中噪声和模糊各占一半 |

全部 12 次实验使用 49,000 张训练图、1,000 张验证图和完整 10,000 张官方测试图。使用三个配对种子（17、29、43），每次训练 15 轮。以原始验证集准确率选权重，并对原始测试条件及四种退化的三个强度等级进行评估。

## 复现

以下命令在 PowerShell 中运行。数据路径指向包含 `cifar-10-batches-py` 子目录的 Assignment 2 数据目录。数据加载使用 `download=False`。

```powershell
conda activate cs231n
$cifarDir = '<本机 Assignment 2>/cs231n/datasets'
python experiment.py --data "$cifarDir" --out runs
python analyze.py --data "$cifarDir" --runs runs --out results
```

正式实验使用 Python 3.10、PyTorch 2.5.1+cu121、torchvision 0.20.1+cu121、NumPy 2.2.6 和 Matplotlib 3.10.9，在 RTX 3050 Ti Laptop GPU 上运行。可以在训练命令中添加 `--device cpu`，另选输出路径。程序针对同一输出目录自动跳过已经完整完成的运行；更改训练参数、程序版本或运行环境后需要另选输出路径。

`runs` 保存实验配置，以及各组各随机种子的训练日志、最佳验证权重、测试预测和指标。`analyze.py` 从逐样本预测复核准确率和汇总结果，输出 CSV、JSON 以及 PNG 和 SVG 图。逐种子差值的单位为百分点。

## 来源

- [CIFAR-10 原始数据和引用信息](https://cave.cs.toronto.edu/kriz/cifar.html)
- [Stanford CS231N 2025 Assignment 2](https://cs231n.github.io/assignments2025/assignment2/)
- [Hendrycks 与 Dietterich，Benchmarking Neural Network Robustness to Common Corruptions and Perturbations，ICLR 2019](https://arxiv.org/abs/1903.12261)
