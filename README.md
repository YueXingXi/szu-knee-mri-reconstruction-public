# 4× 欠采样膝关节 MRI 重建

本项目从单线圈复数 k 空间重建膝关节 MRI。U-Net 预测图像幅度，六步条件扩散补全未采集信号，轻量校正网络再用三轮 Haar 小波调节细节。每轮更新都限制在未采集的有效编码列内，末轮回填实测信号。

在 fastMRI 膝关节数据的 19 人内部复核中，最终模型的 **SSIM 为 0.71223，HFEN 为 0.67110**。相对训练 1,200 步的 U-Net，SSIM 提高 0.01782，HFEN 降低 6.69%。相对训练 4,800 步的引导 U-Net，HFEN 更低，SSIM 未显示明确优势。

[快速开始](#快速开始) · [免训练推理与评测](#免训练推理与评测) · [数据和权重](#数据和权重) · [训练](#训练) · [评测](#评测) · [单片推理](#单片推理) · [结果与误差分析](#结果与误差分析)

**已有配套权重时，安装环境后即可[直接推理与评测](#免训练推理与评测)。** 公开仓库不含实验权重。仅下载代码和 fastMRI 数据时，需要先训练模型。没有权重也可运行合成测试和重绘报告图表。

**实验数据来自 NYU fastMRI Knee Singlecoil Validation。** 本地使用了官方验证集的全部 199 卷。最终模型只使用这一套真实数据。仓库提供[数据清单](Code/data/manifest.json)和[合成输入](Code/data/phantom.npz)，真实 H5 由使用者向 [NYU 申请获取](https://fastmri.med.nyu.edu/)。

## 复现材料索引

| 内容 | 文件与运行说明 |
| --- | --- |
| 1. 源代码 | [训练](Code/src/knee_mri/train.py) · [推理](Code/src/knee_mri/inference.py) · [评测](Code/src/knee_mri/evaluate.py) |
| 2. 配置 | [训练超参数](Code/configs/train.json) · [模型结构](Code/src/knee_mri/models.py) · 用 `--data`、`--cache`、`--weights` 指定本地目录 |
| 3. 依赖 | [requirements.txt](Code/requirements.txt) · [pyproject.toml](Code/pyproject.toml) |
| 4. 运行说明 | [安装与重绘图表](#快速开始) · [预处理与训练](#训练) · [单片推理](#单片推理) · [评测](#评测) |
| 5. 结果与关键图 | [主表](Code/results/published/summary.csv) · [消融表](Code/results/published/ablation.csv) · [低分样本分析](#结果与误差分析) · [本地生成真实失败样本图](#评测) |
| 6. 数据与权重 | [获取、划分和校验](Code/data/README.md) · [使用已有权重](#免训练推理与评测) · [从头训练权重](#训练) |

![五种方法按患者等权统计的 SSIM、PSNR、NMSE 和 HFEN](Code/results/published/comparison.png)

## 快速开始

需要 Python 3.11 或更高版本。如果已经解压了含代码的本地复现包，直接进入其中的 `Code/` 目录，跳过下面两条命令。

```bash
git clone https://github.com/YueXingXi/szu-knee-mri-reconstruction-public.git
cd szu-knee-mri-reconstruction-public/Code
```

在 `Code/` 目录创建虚拟环境。下文所有命令均在该目录执行。

```bash
python -m venv .venv
```

Windows PowerShell 运行 `.\.venv\Scripts\Activate.ps1`，Linux 或 macOS 运行 `source .venv/bin/activate`。使用 NVIDIA GPU 时，先按 [PyTorch 安装指南](https://pytorch.org/get-started/locally/) 选择与驱动匹配的版本。

```bash
python -m pip install --upgrade pip
python -m pip install -e .
```

安装脚本读取 [requirements.txt](Code/requirements.txt)。如果只需复核报告图表或检查代码，可在 CPU 上运行以下命令，无需 MRI 数据或预训练权重。

```bash
python -m knee_mri.audit --example data/phantom.npz
python -m unittest discover -s tests -v
python -m knee_mri.figures --input results/published/summary.csv --output runs/summary
```

测试使用临时合成 H5 跑通全部训练阶段，验证测量保护、缓存校验、评分汇总和绘图。`runs/summary/` 下会生成 `comparison.png` 和 `failures.png`。

本次复核环境为 Windows、Python 3.13.9、PyTorch 2.14.1+cu126、NumPy 2.5.4、SciPy 1.18.1、h5py 3.16.0、scikit-image 0.26.0、Matplotlib 3.11.2 和 RTX 4060 Laptop 8 GB。不同设备及库版本可能引入数值差异。

## 免训练推理与评测

### 1. 放置三份最终权重

如果已有完整本地复现包，`Code/weights/` 内已包含下表中的三个子目录，请直接执行第 2 步。若单独持有经授权的 `knee-mri-r4-weights.zip`，将它放入 `Code/`，确认该目录下没有需要保留的同名权重，再解压一次。

```bash
python -m zipfile -e knee-mri-r4-weights.zip .
```

每个子目录都应有 `model.pt`、`protocol.json` 和 `training.json`。请保留原始文件和换行格式，加载时会检查文件摘要以及三个组件是否配套。

| 相对于 Code 的目录 | 组件 | 报告权重 SHA-256 前 12 位 |
| --- | --- | --- |
| `weights/refined_s13/` | 六步条件扩散 | `2a0fbd7425bf` |
| `weights/unet_long_s13/` | U-Net 幅度引导 | `04de37d833ad` |
| `weights/calibration_s13/` | 三轮共享校正头 | `418463b36c0d` |

权重包不含病例数据。单独权重 ZIP 的 SHA-256 为 `3f5aab4d5f9ea8a9c377bd12e8faf2389773a71adc5647f4cc17e3f9c0b39692`。

### 2. 用合成测量检查推理

这一步只需权重和仓库自带的体模，CPU 即可运行。第一条命令生成重建结果，第二条命令绘制参考图、零填充图、重建图和误差图。

```bash
python -m knee_mri.inference --weights weights --input data/phantom.npz --output runs/demo/result.npz --device cpu
python -m knee_mri.phantom --output runs/demo --result runs/demo/result.npz
```

运行成功时会显示 `10 network calls`。打开 `runs/demo/phantom.png` 查看结果。自己的 NPZ 输入格式见[单片推理](#单片推理)。

### 3. 从原始 H5 复核主表

先按[数据说明](Code/data/README.md)取得 199 个 H5 文件。评测程序逐片生成欠采样测量，无需生成训练缓存，也无需运行 `knee_mri.train`。以下命令自动选择可用的 CUDA 或 CPU。

```bash
python -m knee_mri.evaluate --data data/singlecoil_val --weights weights --output runs/eval_r4
```

已有数据时可将 `--data` 换成实际目录。快速试跑可加 `--limit 1` 并另设 `--output runs/check_one`。每次推理使用新的输出文件，每次评测使用新的输出目录。

完整评测覆盖 19 人、40 卷、120 张切片。核对 `runs/eval_r4/summary.csv` 中的 `all,final` 行，参考结果为 SSIM 0.71223、PSNR 31.382 dB、NMSE 0.04125、HFEN 0.67110。最低 SSIM 样本图保存在 `runs/eval_r4/worst_slice.png`。不同设备产生的随机噪声和浮点计算结果可能略有差异。

## 数据和权重

1. 在 [NYU fastMRI 申请页](https://fastmri.med.nyu.edu/) 阅读协议并提交个人申请。选择 Knee MRI 原始 k 空间的 **Knee Singlecoil Validation**，按授权邮件的指引下载。数据来源与引用见 [NYU 数据目录](https://datacatalog.med.nyu.edu/dataset/10389)。
2. 将 199 个原名 `.h5` 文件直接放入 `Code/data/singlecoil_val/`。若已存于仓库根目录的 `MRIreconstruction/singlecoil_val/`，请在下列所有命令中使用 `--data ../MRIreconstruction/singlecoil_val`，无需移动或重复下载。
3. 运行下方命令检查完整数据。程序只读本机文件，核对分组、抽样顺序和整套 H5 的字节摘要。校验会读取约 19.38 GB 数据。具体算法及异常处理见[数据说明](Code/data/README.md)。

```bash
python -m knee_mri.audit --data data/singlecoil_val
```

**权重获取方式**　已有配套权重可[跳过训练](#免训练推理与评测)。公开仓库暂不提供权重下载，可按[训练步骤](#训练)生成自己的三份推理权重。历史 DDS 仅用于报告对照，复现最终模型无需另取 DDS 权重或其他数据集。

### 数据划分和预处理

官方验证集共 96 人、199 卷、7,135 张切片。下表的“可用切片”统计每组全部原始层数，实际训练和主评测分别只使用 1,200 张和 120 张。项目对同一来源的数据重新划分，所列成绩仅代表内部复核。

| 用途 | 人数 | 卷数 | 可用切片 | 使用方式 |
| --- | ---: | ---: | ---: | --- |
| 训练 | 58 | 121 | 4,357 | 无放回抽取 1,200 张，四阶段复用 |
| 开发选参 | 8 | 16 | 604 | 选择校正参数 |
| 锁定后复核 | 11 | 22 | 774 | 其余开发患者，未用于选参 |
| 历史内部复核 | 19 | 40 | 1,400 | 每卷取 3 层，共 120 张，构成主表 |
| 合计 | 96 | 199 | 7,135 | 同一患者不跨组 |

[data.py](Code/src/knee_mri/data.py) 按 H5 的 `patient_id` 分组，以种子 20261119 确定患者顺序，按 60% / 20% / 20% 分配。同一患者的所有卷留在同一组。训练抽样种子为 13。

从 ISMRMRD 头读取有效相位编码区，保留约 8% 的连续中心线，再从其余有效列无放回抽样，使保留总数约为有效列数的四分之一。训练逐片生成掩膜，评测在每卷内固定掩膜。归一化只使用零填充幅度的第 99 百分位数和中心区域标准差。训练缓存保留中心 320 行和所有编码列，约占 1.1 GB。

## 训练

```bash
python -m knee_mri.data --data data/singlecoil_val --cache runs/cache
python -m knee_mri.train --config configs/train.json --cache runs/cache --output runs/models --device cuda
```

小规模检查可在第一条命令添加 `--samples 1`，并为两条命令指定独立的缓存和输出目录。在没有 GPU 的环境中可使用 `--device cpu`。完整实验使用 [train.json](Code/configs/train.json) 的默认参数。

| 阶段 | 更新步数 | 学习率起点 → 终点 | 输出目录 |
| --- | ---: | --- | --- |
| 条件去噪预训练 | 3,600 | 0.001 → 0.0001 | `diffusion_s13` |
| 六步展开微调 | 1,200 | 0.0004 → 0.00004 | `refined_s13` |
| 幅度引导 U-Net | 4,800 | 0.001 → 0.0001 | `unet_long_s13` |
| 三轮共享校正头 | 1,200 | 0.001 → 0.0001 | `calibration_s13` |

训练使用 Adam、余弦退火、批大小 1 和单个训练种子 13。损失为 `L1 + 0.5 × (1 − SSIM)`。微调使用 128 行图像条带。校正网络训练期间固定两条分支，三轮细节增益为 0.10、0.55、1.00。推理沿用锁定后的增益 1.00、1.45、1.90。

中断后用相同参数和目录重启，可从最近的训练断点继续。每 100 步保存一次。调整配置或输入后请更换输出目录。

**推理只需表中后三个目录。** 每个目录须一起保留 `model.pt`、`protocol.json` 和 `training.json`。加载时验证文件校验值，并检查校正头使用的两份分支权重。首个目录只用于微调初始化。

## 评测

以下命令使用自行训练的 `runs/models/`。使用原实验权重时，按[免训练推理与评测](#免训练推理与评测)操作。

```bash
python -m knee_mri.evaluate --data data/singlecoil_val --weights runs/models --device cuda --output runs/test
```

可添加 `--limit 1` 快速检查一张切片。每次使用新的输出目录，避免覆盖已有结果。评测只运行最终模型，每片调用 1 次引导网络、6 次去噪网络及 3 次校正网络，逐轮核对实测列和编码补零区的残差。

每卷按 `floor((切片数 − 1) × f)` 取层，`f` 分别为 0.25、0.50 和 0.75。在原始幅度尺度的中心 320 × 320 区域，与 `reconstruction_esc` 比较。SSIM、PSNR 使用整卷 ESC 峰值，NMSE 按参考图像能量归一化，HFEN 是以 σ = 1.5 像素的高斯拉普拉斯算子计算的相对误差。先平均同卷各层，再平均同一患者各卷，最后对患者等权平均。

| 本地输出 | 用途 |
| --- | --- |
| `protocol.json`、`scores.csv` | 记录权重摘要、采样设置及逐片得分 |
| `summary.csv`、`comparison.png` | 查看总体及 PD、PD-FS 分序列结果 |
| `failures.csv`、`failures.png` | 查看低分切片组表现 |
| `worst_slice.png` | 查看本次 SSIM 最低切片的零填充、重建、参考及放大四倍的绝对误差 |

## 单片推理

用自行训练的权重重建单张切片，可运行下方命令。原实验权重对应 `--weights weights`。仓库已附带纯数学体模的模拟测量，需重新生成输入时可运行 `python -m knee_mri.phantom --output runs/simulation`。

```bash
python -m knee_mri.inference --weights runs/models --input data/phantom.npz --output runs/retrained/result.npz --device cpu
python -m knee_mri.phantom --output runs/retrained --result runs/retrained/result.npz
```

换用自己的测量时只需运行第一条命令，将 `--input` 改为自己的 NPZ，`--output` 指向新文件。输入使用居中、正交归一化的二维傅里叶变换约定。

| NPZ 字段 | 类型与形状 | 含义 |
| --- | --- | --- |
| `measured` | complex64，H × W | 复数 k 空间，H 和 W 均至少 320，未测列可填零 |
| `mask` | bool，W | 已采集列，至少一列为真 |
| `support` | bool，W | 有效编码列，必须覆盖全部已采集列 |

只给实测数据和掩膜即可推理。输出含原网格复数图像 `reconstruction`、中心幅度图 `magnitude`、逐步残差 `residuals` 及参数与权重摘要。输出沿用输入尺度。默认 `--seed 13 --noise 0.2 --strength 0.9`，批量评测使用文件名与层号生成每张切片的种子。

## 结果与误差分析

主表对应期末汇报的 19 人历史内部复核。下表的四个基线来自同批测量的历史记录。代码仅保留最终模型，离线绘图直接读取汇总表。

| 方法 | SSIM ↑ | PSNR ↑ (dB) | NMSE ↓ | HFEN ↓ |
| --- | ---: | ---: | ---: | ---: |
| 零填充 | 0.65616 | 29.526 | 0.05813 | 0.80635 |
| DDS | 0.65224 | 30.071 | 0.05512 | 0.74863 |
| U-Net，1,200 步 | 0.69441 | 30.751 | 0.04479 | 0.71925 |
| U-Net，4,800 步 | **0.71239** | 31.166 | 0.04193 | 0.68656 |
| 最终模型 | 0.71223 | **31.382** | **0.04125** | **0.67110** |

[分序列结果](Code/results/published/summary.csv) · [配对差值与 95% 区间](Code/results/published/contrasts.csv) · [消融结果](Code/results/published/ablation.csv) · [低分切片统计](Code/results/published/failures.csv)

差值按最终模型减对照计算。按患者配对重采样 5,000 次，随机种子为 13。相对 4,800 步 U-Net，SSIM 差值为 −0.00016，95% 区间为 [−0.00218, 0.00150]，HFEN 下降 0.01545。单独开启 Haar 调度后，SSIM 增加 0.00104，HFEN 也增加 0.00052。细节增强有时会放大错误纹理。

消融表仅列可在原始评测记录中核对的四项。`no_gate` 关闭 Haar 调度，`no_calibration` 移除校正网络并保留解析幅度校正，`no_diffusion` 用零填充图替换扩散起点，`diffusion_only` 仅保留六步条件扩散。最后一项同时移除了幅度引导和后续校正，无法单独估计移除 U-Net 的影响。

**哪些样本更难重建？** 按最终模型 SSIM 从低到高选取 12 张切片，各方法比较同一组切片。最终模型的低分组 SSIM 均值为 0.45512，全部 120 张切片均值为 0.70750。这里按切片等权统计，与主表的患者等权口径不同。120 张中有 65 张的 SSIM 低于 4,800 步 U-Net。

![最低十分之一切片与全体切片的 SSIM 对照](Code/results/published/failures.png)

**合成失败示例。** 在下图的分辨率体模上，模型减轻了部分重影，但仍无法准确恢复密集条纹。下排放大青色框内区域。体模只用于说明失真形式，真实低分病例图由评测命令在本机生成。

![合成体模、零填充、最终重建和绝对误差](Code/results/published/phantom.png)

## 代码位置

| 任务 | 文件 |
| --- | --- |
| 数据、掩膜与测量算子 | [data.py](Code/src/knee_mri/data.py) · [operators.py](Code/src/knee_mri/operators.py) |
| 网络和训练 | [models.py](Code/src/knee_mri/models.py) · [train.py](Code/src/knee_mri/train.py) |
| 六步采样和三轮校正 | [pipeline.py](Code/src/knee_mri/pipeline.py) · [inference.py](Code/src/knee_mri/inference.py) |
| 评测与可视化 | [metrics.py](Code/src/knee_mri/metrics.py) · [evaluate.py](Code/src/knee_mri/evaluate.py) · [figures.py](Code/src/knee_mri/figures.py) · [phantom.py](Code/src/knee_mri/phantom.py) |
| 自动化测试 | [tests](Code/tests) |

## 使用范围与引用

本研究限于单中心回顾性欠采样。历史复核组在早期实验中已查看，各方法训练预算不同，只有一个训练种子。4× 表示模拟的采样线比例，不能据此推断临床扫描时间、病灶检出能力或诊断效果。本项目未进行临床验证。

项目代码以 [MIT 许可证](LICENSE) 发布。U-Net 采用 [fastMRI 实现](https://github.com/facebookresearch/fastMRI/tree/91f2df4711adbb6d643df1810f234e4abcf5881b/fastmri/models)，保留其[原许可证](Code/src/knee_mri/fastmri_unet/LICENSE.md)。数据使用另受 [NYU fastMRI 协议](https://fastmri.med.nyu.edu/) 约束。NYU fastMRI Initiative 提供研究数据，其研究人员未参与本项目的数据分析或报告撰写。

- Knoll et al. [fastMRI: A Publicly Available Raw k-Space and DICOM Dataset of Knee Images for Accelerated MR Image Reconstruction Using Machine Learning](https://doi.org/10.1148/ryai.2020190007). Radiology: Artificial Intelligence, 2020.
- Zbontar et al. [fastMRI: An Open Dataset and Benchmarks for Accelerated MRI](https://arxiv.org/abs/1811.08839), 2018.
