# 研究数据与复现说明

最终模型的真实训练、开发和评测数据均来自 **NYU fastMRI Knee Singlecoil Validation**。本地存储的是这套外部数据的授权副本。项目将官方验证集重新分组，因此这里的测试成绩只能用于本研究的内部比较。

| 文件 | 用途 | 获取方式 |
| --- | --- | --- |
| [manifest.json](manifest.json) | 记录实际使用的数据规模、划分、抽样参数和整批校验值 | 已随仓库发布 |
| [phantom.npz](phantom.npz) | 数学合成的单片复数测量，用于检查输入格式与推理 | 已随仓库发布 |
| `singlecoil_val/*.h5` | 真实膝关节 MRI 和 ESC 参考图 | 由使用者向 NYU 申请 |
| `weights/` | 原实验的扩散、引导和校正三个组件 | 仅在本地配套权重包中提供，未随公开仓库上传 |
| `runs/cache/` | 训练用的零填充图像与监督目标 | 在本地执行预处理生成 |
| `runs/models/` | 四阶段训练输出，推理使用其中三个组件 | 在本地执行训练生成 |

以下命令均从 `Code/` 目录执行。环境安装和主结果见[项目 README](../../README.md)。**已有配套权重时，无需生成训练缓存或重新训练。** 按[免训练推理与评测](../../README.md#免训练推理与评测)放置权重后，即可使用合成测量检查推理。完成下方第 2 节的数据准备后，可直接评测真实数据。

## 1. 不下载真实数据也能做的检查

```bash
python -m knee_mri.audit --example data/phantom.npz
python -m unittest discover -s tests -v
python -m knee_mri.figures --input results/published/summary.csv --output runs/summary
```

第一条命令用 [phantom.py](../src/knee_mri/phantom.py) 从几何图形重新生成参考测量，核对文件的字段、形状、数值和掩膜。示例只有 `measured`、`mask`、`support` 三个数组，尺寸为 320 × 320，在 320 列中采集 80 列。这份示例未参与模型训练或报告中真实 MRI 的统计。测试另行生成临时合成 H5，运行四阶段小样本训练。

## 2. 申请与放置真实数据

1. 阅读 [NYU 数据目录](https://datacatalog.med.nyu.edu/dataset/10389)，在 [fastMRI 官方申请页](https://fastmri.med.nyu.edu/) 接受对应协议并填写机构和用途。
2. 使用本人收到的授权链接，选择 Knee MRI 的单线圈验证集。需要原始 k 空间 H5。多线圈、DICOM 或其他划分无法通过本实验的数据校验。
3. 保留原始文件名，解压后让 `--data` 直接指向包含 199 个 H5 的目录。实验文件总共 19,375,391,592 字节，压缩包大小可能不同。下方两种路径按本机情况任选一种。

```bash
# 新下载的数据放在 Code/data/singlecoil_val/
python -m knee_mri.audit --data data/singlecoil_val

# 已有数据放在与 Code 平级的 MRIreconstruction/singlecoil_val/
python -m knee_mri.audit --data ../MRIreconstruction/singlecoil_val
```

[audit.py](../src/knee_mri/audit.py) 只读本地数据。它先检查卷名、患者分组、序列和层数，再复算训练抽样摘要。整套文件校验按原始文件名排序，对每个文件计算 SHA-256，将各文件的 32 字节摘要依序拼接后再计算一次 SHA-256。只发布整批校验值。

如果分组校验失败，请检查下载的是哪一个子集、目录层级、文件是否齐全及是否被改名。若仅 `collection_sha256` 或 `bytes` 不同，说明本机文件与实验副本的字节内容有差异。重新打包 H5 也可能改变校验值，不能单凭此项断定影像发生了改变。

## 3. 实际划分与抽样

| 分组 | 人数 | PD 卷 | PD-FS 卷 | 总卷数 | 可用切片 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 训练 | 58 | 61 | 60 | 121 | 4,357 |
| 开发选参 | 8 | 8 | 8 | 16 | 604 |
| 锁定后复核 | 11 | 11 | 11 | 22 | 774 |
| 历史内部复核 | 19 | 20 | 20 | 40 | 1,400 |
| 合计 | 96 | 100 | 99 | 199 | 7,135 |

PD 表示质子密度加权，PD-FS 表示脂肪抑制的质子密度加权。训练和评测都使用 [data.py](../src/knee_mri/data.py) 的同一套患者划分逻辑。

- **患者分组**　将 `patient_id` 字符串做 SHA-256，取前 20 个十六进制字符作为分组键。按 `20261119|split|分组键` 的 SHA-256 排序，依次分给 58 人训练、19 人开发、19 人内部复核。开发组再按分组键升序取前 8 人选参，其余 11 人用于锁定后复核。
- **训练**　按文件名、层号构建训练池，使用 NumPy 随机种子 13 无放回抽取 1,200 层，覆盖全部 121 卷。其中 PD 615 层、PD-FS 585 层。四阶段复用同一份训练缓存。
- **主评测**　每卷按 `floor((层数 − 1) × f)` 取零起始层号，`f` 为 0.25、0.50、0.75。两种序列各 60 层，共 120 层。每卷先平均各层，再按患者平均各卷，最后 19 人等权。

## 4. 从原始数据生成训练缓存与权重

本节用于从头训练模型。已有 `weights/` 的用户可跳过本节。

用 `ismrmrd_header` 确定有效编码列，在 `kspace` 上做 4× 笛卡尔欠采样。中心约 8% 的列连续保留，其余采样列从有效区无放回抽取。训练逐层使用不同种子，评测同卷共用掩膜。用零填充幅度图的第 99 百分位和中心区域标准差归一化，训练缓存保留中心 320 行及全部编码列。监督目标来自完整复数 k 空间，中心幅度与 `reconstruction_esc` 核对。推理不读取参考图。

```bash
python -m knee_mri.data --data data/singlecoil_val --cache runs/cache
python -m knee_mri.train --cache runs/cache --config configs/train.json --output runs/models --device cuda
python -m knee_mri.evaluate --data data/singlecoil_val --weights runs/models --output runs/test --device cuda
```

完整预处理后，`runs/cache/index.json` 的 `draws` 应与 [manifest.json](manifest.json) 的 `training_selection_sha256` 一致。只抽取少量切片做程序检查时该值会不同。

训练从随机初始化开始。推理加载 `refined_s13`、`unet_long_s13` 和 `calibration_s13`，每个目录包含 `model.pt`、`protocol.json`、`training.json`。没有公开的实验权重下载链接。已有配套权重时可直接将 `--weights` 指向包含上述三个目录的路径。

## 5. 外部资源和使用范围

- **NYU fastMRI** 是最终模型唯一的真实数据来源。项目不需要下载 fastMRI+ 标注、Stanford 数据或额外的官方训练集。原始 H5、个人授权链接、病例图、训练缓存及患者级清单不随仓库分发。其他使用者须按照 [NYU fastMRI 数据协议](https://fastmri.med.nyu.edu/) 单独申请。公开示例完全由数学公式生成。
- **fastMRI U-Net** 是网络源码依赖，遵循其 [MIT 许可证](../src/knee_mri/fastmri_unet/LICENSE.md)。源码许可不授予 MRI 数据的分发权。
- **DDS** 是使用外部预训练权重的历史对照。仓库保留[同批测量的汇总分数](../results/published/summary.csv)，不使用 DDS 权重初始化最终模型。离线绘图重现历史表，真实评测命令只运行最终模型。

引用数据时请注明 NYU fastMRI，并参见 [Knoll 等，2020](https://doi.org/10.1148/ryai.2020190007) 和 [Zbontar 等，2018](https://arxiv.org/abs/1811.08839)。
