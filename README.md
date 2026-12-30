# 4× 欠采样膝关节 MRI 重建

本项目使用 NYU fastMRI 单线圈膝关节数据，从约四分之一的有效 k 空间采样线重建复数图像。U-Net 预测幅度，六步条件扩散估计缺失信号，三轮共享校正网络通过 Haar 小波调节细节。每轮只更新未采集的有效编码列，最后回填实测信号。

在 19 人、40 卷、120 张切片的内部复核中，最终模型达到 **SSIM 0.71223、PSNR 31.382 dB、NMSE 0.04125、HFEN 0.67110**。与训练 4,800 步的 U-Net 相比，HFEN 降低 0.01545，SSIM 未显示明确优势。

[环境安装](#环境安装) · [公开结果复核](#公开结果复核) · [数据与划分](#数据与划分) · [使用已有权重](#使用已有权重) · [从头训练](#从头训练) · [推理与评测](#推理与评测) · [结果与图表](#结果与图表)

## 复现路径

| 手头的材料 | 安装后可以完成的工作 |
| --- | --- |
| 公开仓库 | 用合成数据测试预处理、四阶段训练、推理和评分，离线重绘四张统计图 |
| 公开仓库和授权 H5 数据 | 训练最终模型，运行 120 张切片评测并生成真实病例图 |
| 代码和配套权重 | 跳过训练，运行单片推理。有授权 H5 时可直接复核主表的最终模型行 |

**公开仓库不含原始 MRI、真实病例图或预训练权重。** 代码只保留最终模型。历史基线与消融实验提供汇总记录和绘图命令，未提供旧模型的训练或推理实现。

## 环境安装

使用 Python 3.11 或更高版本。下载 ZIP 后进入解压目录，或使用以下命令克隆。**后续命令全部在包含 `README.md` 和 `requirements.txt` 的仓库根目录执行，无需进入 `Code/`。**

```bash
git clone https://github.com/YueXingXi/szu-knee-mri-reconstruction-public.git
cd szu-knee-mri-reconstruction-public
```

```bash
python -m venv .venv
```

Windows PowerShell 运行 `.\.venv\Scripts\Activate.ps1`，Linux 或 macOS 运行 `source .venv/bin/activate`。如需 GPU，先按 [PyTorch 安装指南](https://pytorch.org/get-started/locally/) 选择匹配驱动的 CUDA 版本。

```bash
python -m pip install --upgrade pip
python -m pip install -e .
python -m pip check
```

[pyproject.toml](pyproject.toml) 直接读取根目录的 [requirements.txt](requirements.txt)。`pip install -e .` 同时安装依赖和 `Code/src` 中的项目包。若已运行 `pip install -r requirements.txt`，仍需安装项目包。

原实验复核环境为 Windows、Python 3.13.9、PyTorch 2.14.1+cu126、NumPy 2.5.4、SciPy 1.18.1、h5py 3.16.0、scikit-image 0.26.0、Matplotlib 3.11.2，使用 RTX 4060 Laptop 8 GB。设备和软件版本不同可能导致数值差异。

## 公开结果复核

只使用仓库文件和 CPU 即可运行以下命令。

```bash
python -m knee_mri.audit --example Code/data/phantom.npz
python -m unittest discover -s Code/tests -v
python -m knee_mri.figures --input Code/results/published/summary.csv --output Code/runs/figures
```

第一条命令检查数学体模的采样掩膜与复数测量。测试在临时目录创建合成 H5，运行小样本训练，重新加载权重，对另一张合成图推理并评分。这些结果仅验证代码流程。最后一条命令读取[公开汇总表](Code/results/published/)，在 `Code/runs/figures/` 重绘主结果、消融、分序列对比和低分样本分析图。

## 数据与划分

### 数据申请和校验

1. 在 [NYU fastMRI 官网](https://fastmri.med.nyu.edu/) 注册，阅读协议并申请 Knee MRI 原始 k 空间数据。按个人授权邮件下载 **Knee Singlecoil Validation**。可在 [NYU 数据目录](https://datacatalog.med.nyu.edu/dataset/10389) 核对来源。
2. 将 199 个原名 `.h5` 文件直接放入 `Code/data/singlecoil_val/`，总计约 19.38 GB。若已有 `MRIreconstruction/singlecoil_val/`，将下面及后续命令中的 `--data` 参数改为该路径即可，无需拷贝。
3. 运行校验命令。[audit.py](Code/src/knee_mri/audit.py) 核对元数据、患者分组和训练抽样顺序，再按文件名顺序对各卷的 SHA-256 摘要整体计算一次 SHA-256，与 [manifest.json](Code/data/manifest.json) 比较。此步骤只读本地数据。

```bash
python -m knee_mri.audit --data Code/data/singlecoil_val
```

数据校验失败时请检查子集、解压层级、卷名和文件完整性。完整复现使用原始单线圈验证集，无需额外的训练集、标注、Stanford 数据或 DDS 权重。即使使用 `--samples 1` 或 `--limit 1` 试跑，程序仍需读取全部 199 卷的元数据以确认患者划分。

### 划分与采样

项目对官方验证集重新分组。下表的“可用切片”包含每组全部原始层数。各组患者互不重叠，主表是同源内部复核结果。

| 用途 | 人数 | PD 卷 | PD-FS 卷 | 总卷数 | 可用切片 | 实际使用方式 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 训练 | 58 | 61 | 60 | 121 | 4,357 | 抽取 1,200 层，四阶段复用 |
| 开发选参 | 8 | 8 | 8 | 16 | 604 | 选择 Haar 调度强度 |
| 锁定后复核 | 11 | 11 | 11 | 22 | 774 | 不参与选参 |
| 历史内部复核 | 19 | 20 | 20 | 40 | 1,400 | 每卷 3 层，共 120 层 |
| 合计 | 96 | 100 | 99 | 199 | 7,135 | |

- **患者分组**　[data.py](Code/src/knee_mri/data.py) 将 `patient_id` 的 SHA-256 前 20 个十六进制字符作为分组键。按 `20261119|split|分组键` 的 SHA-256 排序，依次分为训练、开发和内部复核组。开发组再按分组键升序取前 8 人选参。
- **训练与评测**　按文件名和层号构建训练池，种子 13 无放回抽取 615 张 PD 和 585 张 PD-FS。评测按 `floor((层数 − 1) × f)` 取零起始层号，`f` 分别为 0.25、0.50、0.75。两种序列各 60 层。PD 为质子密度加权，PD-FS 为脂肪抑制的质子密度加权。
- **预处理**　从 `ismrmrd_header` 读取有效编码区，在 `kspace` 上保留约 8% 的连续中心线，再从其余有效列无放回抽样至约四分之一。训练逐层生成掩膜，评测同卷固定掩膜。归一化使用零填充幅度的第 99 百分位数与中心区域标准差。完整复数图用于训练监督，`reconstruction_esc` 用于核对和评分。推理不使用参考图。

## 使用已有权重

仅在已获准使用配套权重时走这条路径。完整本地复现包已包含 `Code/weights/`，可直接进入[推理与评测](#推理与评测)，无需生成训练缓存。若单独持有 `knee-mri-r4-weights.zip`，将 ZIP 放在仓库根目录，确认没有需要保留的同名文件再解压。

```bash
python -m zipfile -e knee-mri-r4-weights.zip Code
```

| 目录 | 用途 | 实验权重 SHA-256 前 12 位 |
| --- | --- | --- |
| `Code/weights/refined_s13/` | 六步条件扩散 | `2a0fbd7425bf` |
| `Code/weights/unet_long_s13/` | U-Net 幅度引导 | `04de37d833ad` |
| `Code/weights/calibration_s13/` | 三轮共享校正头 | `418463b36c0d` |

每个目录均须包含原始的 `model.pt`、`protocol.json` 和 `training.json`。加载时会校验文件内容和组件配套关系，请保留原始换行格式。独立权重 ZIP 的 SHA-256 为 `3f5aab4d5f9ea8a9c377bd12e8faf2389773a71adc5647f4cc17e3f9c0b39692`。

## 从头训练

没有配套权重时，使用授权数据运行以下命令。预处理缓存只包含训练分区，保留中心 320 行和所有编码列，约占 1.1 GB。

```bash
python -m knee_mri.data --data Code/data/singlecoil_val --cache Code/runs/cache
python -m knee_mri.train --cache Code/runs/cache --config Code/configs/train.json --output Code/runs/models
```

[训练配置](Code/configs/train.json) 使用 Adam、余弦退火、批大小 1、种子 13，损失为 `L1 + 0.5 × (1 − SSIM)`。完整训练共 10,800 步。

| 阶段 | 更新步数 | 学习率起点 → 终点 | 输出子目录 |
| --- | ---: | --- | --- |
| 条件去噪预训练 | 3,600 | 0.001 → 0.0001 | `diffusion_s13` |
| 六步展开微调 | 1,200 | 0.0004 → 0.00004 | `refined_s13` |
| 幅度引导 U-Net | 4,800 | 0.001 → 0.0001 | `unet_long_s13` |
| 共享校正头 | 1,200 | 0.001 → 0.0001 | `calibration_s13` |

微调使用 128 行条带。校正头训练时冻结两个分支，三轮细节增益为 0.10、0.55、1.00。推理使用开发组锁定的 1.00、1.45、1.90。每 100 步保存断点，原命令可继续未完成的训练。更换输入或参数时请换用新目录。后续推理仅使用表中后三个组件。

## 推理与评测

下面命令使用配套的 `Code/weights`。**自行训练后，请将 `--weights Code/weights` 换成 `--weights Code/runs/models`。** 未指定设备时自动选择 CUDA 或 CPU。为防止覆盖结果，重新运行时请使用新的输出文件或目录。

### 单张测量推理

```bash
python -m knee_mri.inference --weights Code/weights --input Code/data/phantom.npz --output Code/runs/demo/result.npz --device cpu
python -m knee_mri.phantom --output Code/runs/demo --result Code/runs/demo/result.npz
```

第一条命令加载网络，运行 1 次幅度引导、6 次条件去噪和 3 次校正。第二条只用于体模，生成 `Code/runs/demo/phantom.png`。可运行 `python -m knee_mri.phantom --output Code/runs/simulation` 重新生成模拟测量。

换用自己的 NPZ 时，只运行第一条命令并指定实际输入。二维傅里叶变换采用居中、正交归一化约定。输入包含复数 `measured`（complex64，H × W，两个维度均至少 320）和长度 W 的两个布尔向量 `mask`、`support`。前者标记已采集列，后者覆盖全部有效编码列。输出包括原网格复数图 `reconstruction`、中心幅度图 `magnitude`、逐步残差 `residuals`、推理参数和权重摘要。

### 真实数据评测

```bash
python -m knee_mri.evaluate --data Code/data/singlecoil_val --weights Code/weights --output Code/runs/eval_r4
```

先试跑一张时请加 `--limit 1` 并换用 `--output Code/runs/check_one`。完整运行后，核对 `Code/runs/eval_r4/summary.csv` 的 `all,final` 行和下方主表。真实图像和逐片记录仅保存在本地。

| 评测输出文件 | 内容 |
| --- | --- |
| `protocol.json`、`scores.csv` | 权重摘要、运行参数、逐片得分和测量一致性残差 |
| `summary.csv`、`comparison.png` | 最终模型的总体和分序列结果 |
| `failures.csv`、`failures.png` | SSIM 最低的 10% 切片与全部切片的比较 |
| `worst_slice.png` | 最低分切片的零填充、重建、ESC 参考及放大四倍的绝对误差 |
| `representative_cases.png` | 按 SSIM 升序选取第 1、60、120 张作对照，偶数样本取下中位。只评测一张时省略 |

## 结果与图表

[评分代码](Code/src/knee_mri/metrics.py) 在原始幅度尺度的中心 320 × 320 区域比较重建与 ESC 参考。SSIM 和 PSNR 使用整卷 ESC 峰值，NMSE 以参考图像能量归一化，HFEN 使用 σ = 1.5 像素的高斯拉普拉斯相对误差。各卷先平均切片，同一患者再平均各卷，最后对 19 名患者等权平均。

| 方法 | SSIM ↑ | PSNR ↑ (dB) | NMSE ↓ | HFEN ↓ |
| --- | ---: | ---: | ---: | ---: |
| 零填充 | 0.65616 | 29.526 | 0.05813 | 0.80635 |
| DDS | 0.65224 | 30.071 | 0.05512 | 0.74863 |
| U-Net，1,200 步 | 0.69441 | 30.751 | 0.04479 | 0.71925 |
| U-Net，4,800 步 | **0.71239** | 31.166 | 0.04193 | 0.68656 |
| 最终模型 | 0.71223 | **31.382** | **0.04125** | **0.67110** |

![五种方法的患者等权均值](Code/results/published/comparison.png)

| 分析 | 表格和图 | 主要观察 |
| --- | --- | --- |
| 五组对照 | [主表](Code/results/published/summary.csv) · [图](Code/results/published/comparison.png) | 相对 1,200 步 U-Net，SSIM 提高 0.01782，HFEN 降低 6.69% |
| 分序列比较 | [配对差值](Code/results/published/contrasts.csv) · [图](Code/results/published/sequence_effects.png) | 相对 4,800 步 U-Net，PD 的 SSIM 差为 +0.00319，PD-FS 为 −0.00352，两种序列的 HFEN 均降低 |
| 消融 | [消融表](Code/results/published/ablation.csv) · [图](Code/results/published/ablation.png) | 开启 Haar 调度后，SSIM 增加 0.00104，HFEN 也增加 0.00052，细节增强有代价 |
| 低分切片 | [低分组统计](Code/results/published/failures.csv) · [图](Code/results/published/failures.png) | 按最终模型 SSIM 排序后选最低的 12 张，均值 0.45512。全部 120 张切片等权均值为 0.70750 |
| 合成误差示例 | [体模输入](Code/data/phantom.npz) · [图](Code/results/published/phantom.png) | 最密集条纹仍有失真。该图只用于展示误差形式，未计入患者统计 |

差值均为最终模型减对照，95% 区间由患者配对重采样 5,000 次得到，种子为 13。相对 4,800 步 U-Net，总体 SSIM 差值为 −0.00016，95% 区间为 [−0.00218, 0.00150]。120 张切片中有 65 张的 SSIM 低于该对照。低分组是事后选择，不能解释为临床失败率。

消融表中，`no_gate` 关闭 Haar 调度，`no_calibration` 移除校正网络并保留解析幅度校正，`no_diffusion` 用零填充图替换扩散起点，`diffusion_only` 只保留六步条件扩散。最后一项同时移除了幅度引导和后续校正，不能单独估计移除 U-Net 的影响。

## 代码与使用范围

- 数据和配置见 [数据读取](Code/src/knee_mri/data.py)、[测量算子](Code/src/knee_mri/operators.py)、[数据校验](Code/src/knee_mri/audit.py) 和 [训练配置](Code/configs/train.json)。
- 模型实现见 [网络](Code/src/knee_mri/models.py)、[训练](Code/src/knee_mri/train.py)、[采样和校正](Code/src/knee_mri/pipeline.py) 与 [推理](Code/src/knee_mri/inference.py)。
- 结果生成见 [完整评测](Code/src/knee_mri/evaluate.py)、[统计图](Code/src/knee_mri/figures.py)、[数学体模](Code/src/knee_mri/phantom.py) 和 [自动化测试](Code/tests)。

本实验为单中心回顾性研究，历史复核组在早期实验中已查看，训练只使用一个种子，基线的训练预算也不同。4× 描述模拟采样线比例，无法据此推断真实扫描时间、病灶检出能力或临床效果。

代码遵循 [MIT 许可证](LICENSE)。U-Net 采用 [fastMRI 实现](https://github.com/facebookresearch/fastMRI/tree/91f2df4711adbb6d643df1810f234e4abcf5881b/fastmri/models)，保留其[原许可证](Code/src/knee_mri/fastmri_unet/LICENSE.md)。数据使用另受 [NYU fastMRI 协议](https://fastmri.med.nyu.edu/) 约束。数据由 NYU fastMRI Initiative 提供，其研究人员未参与本项目的数据分析或报告撰写。

1. KNOLL F, ZBONTAR J, SRIRAM A, et al. [fastMRI: A Publicly Available Raw k-Space and DICOM Dataset of Knee Images for Accelerated MR Image Reconstruction Using Machine Learning](https://doi.org/10.1148/ryai.2020190007)[J]. Radiology: Artificial Intelligence, 2020, 2(1): e190007.
2. ZBONTAR J, KNOLL F, SRIRAM A, et al. [fastMRI: An Open Dataset and Benchmarks for Accelerated MRI](https://arxiv.org/abs/1811.08839)[EB/OL]. arXiv:1811.08839, 2018.
