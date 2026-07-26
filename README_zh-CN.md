# 长期护理保险视频评估

[English](README.md)

本仓库是论文 **Long-Term Care Insurance Video Assessment with Visual Availability and Compact
Storage** 的精简开源实现，保留两个可复用的核心模块：

- **TCLSF**：融合视觉、文本和音频表征，并显式利用逐片段视觉可用性完成四级护理等级预测。
- **WS-SCRC**：学习带符号的编码响应，在统一保留预算下生成时空联合 H.264 QP 图。

开源版本不包含生理信号分支，也不包含受限视频、身份信息、私有特征缓存或训练权重。

## 模型架构

![TCLSF 架构](assets/tclsf_architecture.jpg)

![WS-SCRC 架构](assets/wsscrc_architecture.jpg)

## 安装与验证

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
pytest
python scripts/demo.py
```

## 训练 TCLSF

```bash
python scripts/train_tclsf.py \
  --train /path/to/train.npz \
  --val /path/to/val.npz \
  --config configs/tclsf.yaml \
  --output outputs/tclsf
```

NPZ 输入为预提取的逐片段特征，必须包含 `visual`、`text`、`audio`、
`visual_availability`、`label` 和 `episode_id`。详细格式见
[docs/data_format.md](docs/data_format.md)。验证指标按评估事件对片段 logits 做均值池化后计算。

## 代码边界

`src/ltci_video/models/tclsf.py` 是三模态 TCLSF；`src/ltci_video/compression/` 包含
WS-SCRC 的全局响应控制器、局部响应分配器、八维源视频原子特征和 QP 图生成逻辑。
仓库输出 QP 图，但不绑定特定的 H.264 修改版编码器；接入编码后端后，应解码一次并用同一
冻结 TCLSF 检查模型输出漂移。

论文报告的 TCLSF 准确率为 0.734、macro-F1 为 0.642；WS-SCRC 码率为
124.716 kbps，最大约束比为 0.991。这些结果依赖不可公开的受治理数据、派生特征、真实编码
响应和训练权重，不能仅用本仓库源码复现。

## 隐私与发布

原始评估视频包含人脸、声音和健康信息，禁止提交到 GitHub。公开前请完成
[发布检查表](RELEASE_CHECKLIST.md)，尤其需要确认许可证、版权主体、论文链接以及是否能够发布
训练权重。

