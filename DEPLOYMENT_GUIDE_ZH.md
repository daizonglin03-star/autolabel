**自动标注项目跨主机部署说明（源码核查日期：2026-10-22）**

本说明针对当前 `/home/yhn/Documents/dzl/autolabel`，重点覆盖乐事、呀土豆、奥利奥的全局、局部和异常场景图片四点 Pose 标注，同时列出视频流程的额外适配项。本次仅审计、记录环境并验证模块导入，没有改动标注算法，也没有运行全量数据。

## 1. 当前压缩包还缺什么

检查了当前 `autolabel.zip` 的文件目录：没有 LocateAnything 的 `.safetensors` 权重，也没有 `sam3.pt`。主项目约 4.7 GB，体积主要来自 `data/` 内历史视频、标注和训练结果；压缩包大小不能用来判断模型是否齐全。

需要一起交付的资源如下。大小为本机粗略磁盘占用。

| 资源 | 本机位置 | 部署用途 |
|---|---|---|
| 主项目 | `/home/yhn/Documents/dzl/autolabel` | 保留入口、`video_obb_pipeline/`、`configs/sku/`、必要工具 |
| LocateAnything 整个模型目录，约 11 GB，含下面的 SAM 权重 | `/home/yhn/LocateAnything-3B` | 不只是两个权重分片，还需模型自定义 Python、配置、分词器、`batch_utils/` 和 `kernel_utils/` |
| SAM3 权重，约 3.2 GiB | `/home/yhn/LocateAnything-3B/sam3/sam3.pt` | 若已经复制整个 LocateAnything 目录，这个文件已经包含在内 |
| SAM3 源码，约 73 MB | `/home/yhn/Downloads/sam3-main` | `sam3.pt` 本身不包含推理实现和 BPE 词表 |
| 当前自定义 X-AnyLabeling 后端，约 8.3 MB | `/home/yhn/Documents/dzl/X-anglabeling/X-AnyLabeling-Server` | 需保留 `app/`、`configs/` 等实际文件 |
| Python/CUDA 环境信息 | `deployment/environment.reference.json` | 用于复现与比较版本，不是可以直接安装的锁文件 |
| 输入图片 | `/home/yhn/Downloads/6SKU` 下需要处理的序列 | 当前主项目压缩包不自动包含项目外的输入数据 |

**必须交付本机这份 X-AnyLabeling-Server。** 本机后端相对于 Git 提交 `8efd68c8f4d0911886b37b2eb89c1c16fd386d91` 有修改；其中 `app/models/locateanything.py` 增加 1611 行、删除 40 行，另有修改后的后端 YAML 和新增的 `configs/sku_prompts.yaml`。重新 clone 官方仓库，或按照 `pip freeze` 中的 Git 地址安装，都会遗漏这些本地修改。该后端即使在 native batch 模式下也会被导入，用于提示词等逻辑。

**SAM3 软链接不能只复制链接本身。** 本机 `/home/yhn/Documents/dzl/X-anglabeling/sam3Main` 是指向 `/home/yhn/Downloads/sam3-main` 的绝对软链接。交付时复制真实目录内容，例如使用 `rsync -aL`，或打包工具的解引用选项；在同事主机上保留指向旧 `/home/yhn/Downloads/…` 的链接会失效。

旧 `data/`、`__pycache__/`、`.pytest_cache/` 和 `legacy/` 不属于这三个零食图片入口的必要运行资源。可另行归档历史数据，缩小后续交付包。训练、采集和标注属于不同工作流，按用途携带依赖即可。

## 2. 建议部署目录

以下统一使用示例根目录 `/data/auto_label`；同事可换成自己有读写权限的目录。

```text
/data/auto_label/
├── autolabel/                         # 当前项目
├── external/
│   ├── sam3Main/                      # SAM3 的真实源码目录
│   │   └── sam3/
│   │       ├── model_builder.py
│   │       └── assets/bpe_simple_vocab_16e6.txt.gz
│   └── X-AnyLabeling-Server/
│       ├── app/models/locateanything.py
│       ├── app/schemas/shape.py
│       └── configs/
│           ├── auto_labeling/locateanything.yaml
│           └── sku_prompts.yaml
├── models/
│   └── LocateAnything-3B/             # 整个模型目录
│       ├── config.json
│       ├── model.safetensors.index.json
│       ├── model-00001-of-00002.safetensors
│       ├── model-00002-of-00002.safetensors
│       ├── batch_utils/
│       ├── kernel_utils/
│       └── sam3/sam3.pt
└── outputs/
```

设定路径变量，后续命令在同一个 Bash 会话中执行：

```bash
export DEPLOY_ROOT=/data/auto_label
export CODE_ROOT="$DEPLOY_ROOT/autolabel"
export SAM_PARENT="$DEPLOY_ROOT/external"
export XANY_ROOT="$DEPLOY_ROOT/external/X-AnyLabeling-Server"
export LOCATE_MODEL="$DEPLOY_ROOT/models/LocateAnything-3B"
export SAM_WEIGHT="$LOCATE_MODEL/sam3/sam3.pt"
export DATA_ROOT=/data/6SKU
```

这些变量是本说明中组织命令的变量；当前 Python 代码不会自动读取 `LOCATE_MODEL` 等新变量，必须像后面的示例一样传入对应参数。

## 3. 需要适配的路径和文件

| 位置 | 当前需要适配的内容 | 可用的处理方式 |
|---|---|---|
| `video_obb_pipeline/config.py:39` | `DEFAULT_PROJECT_ROOT` | 改成包含 `sam3Main/` 的父目录，或传 `--project-root` |
| `video_obb_pipeline/config.py:44` | `DEFAULT_XANY_SERVER_ROOT` | 改成同事机器的后端目录，或传 `--xany-server-root` |
| `video_obb_pipeline/config.py:47` | `DEFAULT_LOCATE_CONFIG` | 指定后端 `configs/auto_labeling/locateanything.yaml`，或传 `--locate-config` |
| `video_obb_pipeline/config.py:53` | `DEFAULT_LOCATE_CHECKPOINT` | 改为完整 LocateAnything 模型目录，或传 `--locate-checkpoint` |
| `video_obb_pipeline/config.py:56` | `DEFAULT_SAM_CHECKPOINT` | 改为 SAM3 权重文件，或传 `--sam-checkpoint` |
| `video_obb_pipeline/config.py:59` | `DEFAULT_OUTPUT_ROOT` | 视频流程使用；通过 `--output-root` 指定可写目录。图片入口使用 `--output-dir` |
| 三个 `auto_annotate_lays_yatudou_oreo*_locateanything3b_sam.py` | 分别写死四个旧主机默认路径 | 每个入口单独修改，或每次显式传入参数覆盖 |
| 后端 `configs/auto_labeling/locateanything.yaml` | `params.model_path`、`device`、`dtype`、`sku_config_path` | 更新模型位置；保留后端 SKU 配置文件和其相对目录关系 |
| 三个 `run_3sku_lays_yatudou_oreo_*.sh` | 输入根目录、Python 环境、固定分组与日期、输出位置 | 使用支持的环境变量，必要时调整脚本 |
| 旧 `run_3sku_shelf_batch.sh`、`run_3sku_interference_batch.sh` | `INPUT_GROUPS` 是旧主机的完整绝对路径 | 若仍需运行这些旧入口，需逐项修改；它们使用的三类饮料 YAML 与零食 YAML 不同 |
| `examples/run_40s.sh`、旧运行说明 | 示例输入视频和工作目录 | 根据实际视频位置更新 |
| 历史 `data/**/data.yaml`、训练 `args.yaml` 等 | 旧训练数据的绝对路径 | 只有迁移历史训练任务时才需要修改或重新导出 |

两个容易误解的参数：

- `--project-root` 在代码中会再拼接 `sam3Main`。以上布局应传 `/data/auto_label/external`，不是 `autolabel/`，也不是 `/data/auto_label/external/sam3Main`。
- **只传 `--xany-server-root` 不够。** 目前 `--locate-config` 的默认值是原主机的绝对路径；改后端根目录不会重新计算它。迁移时应同时传 `--locate-config "$XANY_ROOT/configs/auto_labeling/locateanything.yaml"`，或统一修改公共默认配置。

**只修改公共 `config.py` 也不够。** 三个零食专用入口会主动向参数中插入旧路径，覆盖公共默认值。最容易验证的部署方式是先用通用图片入口，显式给齐这五个外部路径参数，避免修改多处源码。

专用入口对参数的检查采用 `"--参数名" in argv`，覆盖时使用 `--参数名 路径` 的两个参数形式，便于正确识别。

三个 SKU YAML 的类别、检测提示词、外观阈值、四点定义通常无需因为换主机而修改。必须选择与数据视角匹配的配置：

| 数据 | 配置文件（相对于 `configs/sku/`） |
|---|---|
| 全局 | `retail_3sku_lays_yatudou_oreo_global_locateanything3b_sam.yaml` |
| 局部 | `retail_3sku_lays_yatudou_oreo_local_locateanything3b_sam.yaml` |
| 异常干扰 | `retail_3sku_lays_yatudou_oreo_interference_locateanything3b_sam.yaml` |

## 4. Python、GPU 与依赖适配

当前主机实际检查到的环境如下。这是审计时的版本快照，并不意味着同事必须使用相同型号 GPU、相同驱动版本。

| 项目 | 本机值 |
|---|---|
| 系统 | Ubuntu 24.04.4，Linux x86_64 |
| CPU / 内存 | 32 个逻辑线程；约 60 GiB 可见内存 |
| GPU | RTX 5090，约 32 GB 显存，计算能力 12.0 |
| NVIDIA 驱动 | 595.84 |
| Python | 3.12.14，Conda 环境 `locateanything` |
| PyTorch / torchvision | 2.14.0 / 0.29.0 |
| PyTorch 自带 CUDA runtime | 13.0 |
| Transformers / PEFT | 4.57.6 / 0.20.0 |
| NumPy / OpenCV | 1.26.4 / 4.11.0.86 |
| timm / einops | 1.0.29 / 0.8.2 |
| setuptools / Triton | 80.10.2 / 3.8.0 |

完整记录见 `deployment/environment.reference.json`。本次成功导入了 `app.models.locateanything`、`sam3.model_builder` 和 `sam3.model.sam3_image_processor`，未加载模型权重运行推理。

本机环境长期混用过其他工具，`pip check` 并非全部通过：发现与当前图片标注无关的 `typeguard`、`lxml` 缺项，后端声明的 `opencv-python-headless` 与实际安装的普通 OpenCV 包名不一致，以及 decord 的旧 wheel 标签不匹配当前平台。具体 decord wheel 标签是 `cp36-cp36m-manylinux2010_x86_64`，虽然本机测试可以导入，仍不应原样作为 Python 3.12 的可移植安装包。图片入口不需要 decord；实际用到 SAM 视频解码分支时，应在目标主机另装兼容构建并验证。因此建议按实际工作流建立干净环境，不能把整个 293 包的现状当成已经整理过的通用锁文件。

迁移注意点：

1. 建议继续使用 Linux x86_64 和 Python 3.12。现有 `.sh` 使用 Bash、GNU find 和 `mapfile`，不能直接作为 Windows PowerShell 命令执行。Windows 可使用配置好 GPU 的 WSL2 Ubuntu，但路径、驱动和可用显存仍需单独验证。macOS/MPS 不属于当前 CUDA/Triton 流程已验证的部署目标。
2. 先安装适配同事 GPU 与驱动的 CUDA 版 PyTorch 和匹配的 torchvision，再装其他依赖。GPU 驱动需支持所选 PyTorch 的 CUDA runtime；本机装有什么 `nvcc` 不是唯一判断条件。普通预编译 PyTorch 推理一般不要求单独安装完整 CUDA Toolkit；编译自定义内核或扩展时另行满足编译工具要求。
3. 若同事也使用 5090，PyTorch 构建应支持 `sm_120` 或具备适当的兼容执行能力，并实际跑通一个 CUDA 运算。能执行 `nvidia-smi`、能导入 torch，并不代表模型内核一定可用。
4. 当前 native batch runtime 固定使用 CUDA + `bfloat16`，图片 SAM 阶段也固定使用 BF16 autocast。部署前检查 BF16 支持。仅传 `--locate-dtype float16` 不会完整改造这两处；不支持 BF16 的 GPU 需要进一步改代码和验证。
5. 当前 `requirements.txt` 只写了少量未锁版本的基础依赖，不足以从零复现。实际还依赖 `torchvision`、`peft`、`accelerate`、`timm`、`einops`、`iopath`、`ftfy`、`huggingface-hub`、`loguru`、`pydantic`、`psutil` 等。SAM 源码还包含 Triton 相关导入，需要在目标平台确认。
6. 当前 SAM 源码使用 `pkg_resources`，本机 `setuptools==80.10.2` 可导入。迁移时应保留该兼容版本，或单独验证新的 setuptools；NumPy 建议保持 1.26.4，避免改变现有 SAM 源码的 `<2` 依赖约束。Transformers 保持 4.57.6，避免直接升级到 5.x 后影响自定义模型。
7. 默认使用 `sdpa`。本机没有安装 `flash-attn`，核心导入已通过；FlashAttention 不是复现当前默认流程的必装项。先跑通默认模式，再考虑额外加速库。
8. 模型加载使用本地目录与本地 SAM 权重；图片入口的 SAM 调用设置了 `load_from_HF=False`。目录与代码完整时，核心标注不依赖在线 API 服务；安装依赖可能需要网络。额外使用其他模型或远程服务另计。

新环境可先这样创建：

```bash
conda create -n locateanything python=3.12 -y
conda activate locateanything
```

接着从 PyTorch 官方渠道安装适合目标 GPU/驱动的 CUDA 版 torch 与匹配 torchvision。本机组合为 `torch==2.14.0`、`torchvision==0.29.0`、CUDA 13.0；复用前确认目标平台可获得该构建且驱动兼容。不要先执行未锁版本的项目 requirements 让它自动决定 GPU 软件栈。

GPU 软件栈确定后，可按本机关键依赖版本安装：

```bash
python -m pip install \
  transformers==4.57.6 tokenizers==0.22.2 peft==0.20.0 accelerate==1.15.0 \
  numpy==1.26.4 opencv-python==4.11.0.86 Pillow==12.3.0 PyYAML==6.0.3 \
  timm==1.0.29 einops==0.8.2 iopath==0.1.10 ftfy==6.1.1 \
  regex==2026.9.10 huggingface-hub==0.36.2 safetensors==0.8.0 \
  loguru==0.7.3 pydantic==2.13.5 psutil==7.2.2 \
  pycocotools==2.0.11 tqdm==4.70.1 \
  typing-extensions==4.16.0 setuptools==80.10.2

python -m pip install -e "$SAM_PARENT/sam3Main" --no-deps --no-build-isolation
```

该安装命令为本机关键包的复现参考，尚未在同事的主机上执行验证。Triton 应与所选 torch/平台配套，不能跨平台照搬本机二进制包。

后端源码由项目加入 Python 导入路径，运行这三个图片入口无需启动 X-AnyLabeling HTTP 服务，也不要求安装它的桌面 GUI。保留后端源码和核心 Python 依赖即可；若同事同时要运行完整服务，再按后端自己的依赖与端口配置部署。不要无差别安装服务的全部可选模型依赖，避免覆盖已确认的 GPU/OpenCV 组合。

如使用环境导出辅助迁移，可在原主机执行：

```bash
conda activate locateanything
conda env export -n locateanything --no-builds > environment.original.yaml
python -m pip freeze > pip-freeze.original.txt
```

导出文件需要清理原主机的 `prefix:`、本地 `file:///…` 安装地址和 editable 路径，再针对目标硬件选择 GPU 包。本机 SAM3 是 editable 安装，路径是 `/home/yhn/Downloads/sam3-main`；`packaging` 的导出记录也包含 Conda 构建机路径。后端的 Git 安装记录无法保留前述本地修改。直接复制 Conda 环境目录、直接照抄原始 `pip freeze` 都不能保证迁移成功。

## 5. 运行前检查

激活环境、设置第 2 节的变量后，执行以下检查。它只检查依赖与路径，并运行一个很小的 GPU 运算，不运行图片标注。

```bash
nvidia-smi
python - <<'PY'
import os, sys, json
from pathlib import Path
import torch, torchvision, transformers, peft, cv2, yaml, numpy

root = Path(os.environ['CODE_ROOT'])
xany = Path(os.environ['XANY_ROOT'])
sam = Path(os.environ['SAM_PARENT']) / 'sam3Main'
model = Path(os.environ['LOCATE_MODEL'])
weight = Path(os.environ['SAM_WEIGHT'])
required = [
    root / 'auto_annotate_3sku_locateanything3b_sam.py',
    xany / 'app/models/locateanything.py',
    xany / 'configs/auto_labeling/locateanything.yaml',
    xany / 'configs/sku_prompts.yaml',
    sam / 'sam3/model_builder.py',
    sam / 'sam3/assets/bpe_simple_vocab_16e6.txt.gz',
    model / 'config.json',
    model / 'model.safetensors.index.json',
    model / 'batch_utils/__init__.py',
    model / 'kernel_utils/__init__.py',
    weight,
]
for p in required:
    assert p.is_file(), f'Missing file: {p}'
index = json.loads((model / 'model.safetensors.index.json').read_text())
for filename in set(index['weight_map'].values()):
    assert (model / filename).is_file(), f'Missing weight shard: {filename}'
assert torch.cuda.is_available(), 'CUDA unavailable'
assert torch.cuda.is_bf16_supported(), 'Current pipeline requires BF16 support'
print('Python:', sys.executable)
print('Torch:', torch.__version__, 'CUDA:', torch.version.cuda)
print('GPU:', torch.cuda.get_device_name(0))
print('Arch:', torch.cuda.get_arch_list())
x = torch.ones((32, 32), device='cuda', dtype=torch.bfloat16)
print('BF16 CUDA check:', (x @ x).sum().item())
torch.cuda.synchronize()
sys.path.insert(0, str(xany))
sys.path.insert(0, str(sam))
import app.models.locateanything as backend
import sam3.model_builder as builder
print('Locate backend:', backend.__file__)
print('SAM builder:', builder.__file__)
print('Basic deployment checks passed; model inference still needs a sample run.')
PY
```

检查实际导入来源尤其重要：机器上如果安装了其他名为 `sam3` 或 `app` 的包，应以输出的文件路径为准，确保加载的是交付的这一份。

## 6. 先做 10–20 张图片的部署验证

先选择同一类视角的 10–20 张代表图片，放进单独的样本目录；建议包含遮挡、倾斜、边缘裁切及饮料干扰。来自不同序列的图片若文件名相同，复制到样本目录时需重命名，避免覆盖。

下例采用异常场景 YAML 和单独准备的 18 张图片；全局、局部场景替换 YAML。输入目录应只包含准备好的样本。

```bash
conda activate locateanything
cd "$CODE_ROOT"

OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 NUMEXPR_NUM_THREADS=16 \
python auto_annotate_3sku_locateanything3b_sam.py \
  --input-dir /data/sample_interference18 \
  --output-dir "$DEPLOY_ROOT/outputs/deploy_test_interference18" \
  --sku-config configs/sku/retail_3sku_lays_yatudou_oreo_interference_locateanything3b_sam.yaml \
  --project-root "$SAM_PARENT" \
  --xany-server-root "$XANY_ROOT" \
  --locate-config "$XANY_ROOT/configs/auto_labeling/locateanything.yaml" \
  --locate-checkpoint "$LOCATE_MODEL" \
  --sam-checkpoint "$SAM_WEIGHT" \
  --batch-size 4 \
  --max-images 18

python tools/validate_pose_dataset.py \
  "$DEPLOY_ROOT/outputs/deploy_test_interference18/dataset"
```

`--max-images` 是按文件路径排序后取前 N 张，不是随机采样；随机选择应在准备样本时完成。先保证至少 10 张有效图片。这里主批次从 4 起步，实际应按同事 GPU 显存调节；YAML 的切片批次需另行考虑，见下一节。

验收看四件事：

- 日志显示 `[LOCATE] backend = NVIDIA native batch runtime`。如果出现 `native batch unavailable; falling back to X-AnyLabeling serial backend`，模型可能仍然运行，但速度会下降，需要查看紧随其后的异常原因。
- `preview/` 内确实只标乐事、呀土豆、奥利奥，逐张对照原图核查数量、误检、遮挡与四点位置。结构校验通过不代表没有漏标或误标。
- `dataset/` 中每个实例有一个 rotation 和四个同组 point。三类均开启 Pose 时，应核对实例数、四点数和顺序，不能只检查 JSON 是否可解析。
- 查看 `summary.json`、每张日志及 `locate_debug/`，确认未用错视角 YAML、未意外读取旧缓存或输出。

已有 `tools/validate_pose_dataset.py` 会检查四点顺序、孤立点等结构问题，但允许没有 Pose 点的 OBB 实例；对本任务还应检查全部 OBB 均配四点。它也不检查识别准确率。现有 `validate_obb_dataset.py` 针对纯 OBB 数据，不应直接用来校验混合四点的 `dataset/`。

图片入口输出 X-AnyLabeling/LabelMe JSON、预览、掩膜和统计，并非直接输出 YOLO-Pose 训练 TXT。后续训练时需转换为对应格式，固定类别映射、四点顺序 `top-left / bottom-left / top-right / bottom-right`、`kpt_shape` 与可见性编码。JSON 内的 rotation 与四点是同一实例的关联标注，转换时不要把 rotation 当成额外类别，也不要在仍需分组的阶段先删除它。

## 7. 批处理脚本的适配与完整命令

| 当前零食脚本 | `INPUT_ROOT` 含义 | 参数转发与 dry-run |
|---|---|---|
| `run_3sku_lays_yatudou_oreo_global.sh` | 指向 `6SKU/00_全局视角` | **当前不转发命令行参数，也不支持 `--dry-run`** |
| `run_3sku_lays_yatudou_oreo_local.sh` | 指向 `6SKU` | 支持附加参数及 `--dry-run` |
| `run_3sku_lays_yatudou_oreo_interference.sh` | 指向 `6SKU` | 支持附加参数及 `--dry-run` |

局部脚本固定要求分组名：`02_一层货架0度`、`03_一层货架其他角度`、`04_二层货架0度`、`05_二层货架其他视角`、`07_三层货架其他视角`。异常脚本固定要求：`08_一层异常处理`、`09_二层异常处理`、`10_三层异常处理`。仅有 `2/3/8/9` 这类简写目录不会匹配；修改 `INPUT_ROOT` 不能同时修改这些组名。

三个脚本均固定搜索日期模式 `20261015_*`。新采集日期需要修改匹配模式。脚本还要求候选目录顶层有图片，当前输出的图片在 `dataset/` 子目录内，通常会被这项检查跳过；若改为递归查找、放宽扫描规则或把图片放在输出顶层，需要明确排除输出目录。局部和异常脚本可先用 dry-run 核对实际扫描范围。

批处理结果默认写在各输入序列旁边，所以原数据父目录需要有写权限；如同事的输入来自只读盘，应调整脚本输出目录，或使用 Python 入口显式指定独立 `--output-dir`。三个零食批处理脚本都传入 `--force`；重跑会重写对应结果。部署验证使用独立的新输出目录更容易检查。

局部或异常批处理：激活目标环境并设置路径变量后，先运行以下干运行：

```bash
cd "$CODE_ROOT"
export PIPELINE_PYTHON="$(python -c 'import sys; print(sys.executable)')"

INPUT_ROOT="$DATA_ROOT" PIPELINE_THREADS=16 PIPELINE_BATCH_SIZE=4 \
bash run_3sku_lays_yatudou_oreo_interference.sh --dry-run \
  --project-root "$SAM_PARENT" \
  --xany-server-root "$XANY_ROOT" \
  --locate-config "$XANY_ROOT/configs/auto_labeling/locateanything.yaml" \
  --locate-checkpoint "$LOCATE_MODEL" \
  --sam-checkpoint "$SAM_WEIGHT"
```

确认列出的目录与命令正确、样本质量达到要求后，去掉 `--dry-run` 才会开始标注。局部流程只需替换为 `run_3sku_lays_yatudou_oreo_local.sh`。显式指定 `PIPELINE_PYTHON` 可避免意外落入 base 环境或其他同名 Conda 环境。

**全局脚本目前不能照搬上述附加参数写法。** 可以先对一个全局原始序列直接调用 Python，给齐路径和 YAML：

```bash
python "$CODE_ROOT/auto_annotate_3sku_locateanything3b_sam.py" \
  --input-dir "$DATA_ROOT/00_全局视角/20261015_113727" \
  --output-dir "$DEPLOY_ROOT/outputs/global_20261015_113727" \
  --sku-config "$CODE_ROOT/configs/sku/retail_3sku_lays_yatudou_oreo_global_locateanything3b_sam.yaml" \
  --project-root "$SAM_PARENT" \
  --xany-server-root "$XANY_ROOT" \
  --locate-config "$XANY_ROOT/configs/auto_labeling/locateanything.yaml" \
  --locate-checkpoint "$LOCATE_MODEL" \
  --sam-checkpoint "$SAM_WEIGHT" \
  --batch-size 4
```

该命令处理一个序列的全部图片；部署抽样时必须加 `--max-images 10` 至 `20` 或使用样本目录。要复用全局批处理 shell，需要先更新该专用 Python 入口的四个路径及公共 `DEFAULT_LOCATE_CONFIG`，或给全局 shell 增加参数转发；现有全局 shell 后面直接追加路径参数会被忽略。不要对该全局 shell 使用未经实现的 `--dry-run`，它不会因此停止标注。

## 8. 性能与显存设置

- 同样的 5090 32 GB 主机可在样本验证后使用 `PIPELINE_THREADS=32`、`PIPELINE_BATCH_SIZE=8`。其他硬件先从 8–16 个 CPU 线程、主批次 1–4 起步，再根据耗时与显存调整；这些是起步建议，不是显存适用保证。
- **主批次和切片批次是不同设置。** Shell 的 `PIPELINE_BATCH_SIZE` 对应 `--batch-size`，只控制主检测批次。三个 SKU YAML 中 `pipeline.locate_tiling.batch_size` 以及各类别 `metadata.recovery_tiling.batch_size` 仍有独立的 8。小显存机器即使把主批次降为 1，也可能在切片恢复时 OOM；需要同步降低这些值。
- SAM 分辨率默认 1008。先保持，只有目标 GPU 无法承载时再降低并重新检查四点精度。主批次不是 SAM 分辨率，也不能据此保证 SAM 的显存开销。
- 先保持 SDPA 和关闭 `--sam-compile` 的默认方式。编译与其他注意力实现属于额外性能调优，需要匹配目标架构并计入首次启动成本。
- 运行时看是否发生 native batch 回退，以及实际空闲显存。单张 GPU 上同时启动多份脚本不等于更快，还会复制模型占用显存。
- 多 GPU 机器可在启动整个流程前设置 `CUDA_VISIBLE_DEVICES=0` 或需要使用的物理卡号，使 Locate 与 SAM 看到一致的目标卡。仅指定 `--locate-device cuda:1` 不会让图片 SAM 阶段自动跟随，因为当前 SAM 代码使用默认 `cuda`。
- 内存、磁盘和权限也影响运行：图片输出会复制原图，并保存 JSON、预览、掩膜、调试图；按实际图片和分辨率预留空间。SSD 可减少读写等待。仅 11 GB 权重空间不包括环境、原图和这些输出。
- 不建议为了迁移而关闭已有的小目标/漏标恢复策略；若调整切片、分辨率或阈值，重新做代表图片质量检查。

## 9. 视频、采集与训练的额外适配

若同事只运行三类图片标注，本节依赖无需全部安装。

- 视频入口是 `run_pipeline.py`，其模型路径也使用公共配置；将输入视频和 `--output-root` 改到目标主机。`--project-root` 仍是 SAM3 源码的父目录。视频导出依赖 OpenCV 的视频解码/编码能力，需用实际编码格式试读与试写。
- SAM 视频解码分支包含运行时导入 decord 的实现；如所选视频流程用到该分支，需要安装适配目标 Python/系统的 decord 构建。本机旧 decord wheel 的平台元数据存在问题，不能直接复制或据此承诺新机可安装。
- `tools/batch_annotate_videos.py` 和 `run_soda_green_dataset.py` 支持四个模型/后端路径覆盖；若需额外指定 `--locate-config`，通过最后的 `--pipeline-extra --locate-config ...` 传给底层。视频分块、RAM/VRAM guard 参数需按目标显存调整，不能把图片入口参数直接套到视频入口。
- 当前视频预处理实现通过 OpenCV 顺序解码并按时间戳取帧，不强制依赖系统 ffmpeg 命令。某些编码无法读写时，再检查 OpenCV 的 FFmpeg/GStreamer 后端或安装相应系统工具。
- `tools/capture_d435_video.py` 另需 `requirements-d435.txt` 中的 `pyrealsense2`、可用的 RealSense 设备、USB 权限和驱动；预览窗口还需图形环境。仅离线图片标注不需要相机、`pyrealsense2` 或桌面环境。
- 无图形界面的服务器可按需要选 `opencv-python-headless`；本机为普通 `opencv-python`，不要同时混装两种 cv2 分发包。Linux 上报 `libGL.so.1` 等库缺失时，安装匹配的系统库或选用 headless。截图预览文件生成与相机实时 GUI 预览是两种不同需求。
- 训练依赖、数据集转换、`data.yaml` 的 `path/train/val` 和关键点映射需要另行适配。已打包的历史训练 `args.yaml` 不是新主机可直接运行的配置。

## 10. 常见问题定位

| 表现 | 优先核查 |
|---|---|
| 找不到旧 `/home/yhn/...` | 三个专用入口、公共默认值、是否漏传 `--locate-config`、shell 是否支持转发 |
| `No module named sam3` | `--project-root` 是否为含 `sam3Main/` 的父目录；软链接是否失效 |
| `No module named app` 或导入了错误的 `app` | 后端源码路径、`app/` 是否交付完整、实际导入位置 |
| 找不到 `sku_prompts.yaml` | 后端 YAML 的 `params.sku_config_path` 与后端 `configs/` 是否一起迁移 |
| 找不到 BPE 词表 | 是否只复制了 SAM 的 `.py`，遗漏 `sam3/assets/bpe_simple_vocab_16e6.txt.gz` |
| 找不到权重分片或模型类 | 是否完整复制 LocateAnything 模型目录和自定义 Python 文件 |
| `pkg_resources` 导入失败 | SAM 源码与 setuptools 版本是否匹配 |
| CUDA 不可用 / 内核架构不支持 | 驱动、CUDA 版 torch、GPU 架构支持、实际小算子测试 |
| BF16 报错 | GPU 是否支持 BF16；native runtime 和 SAM autocast 的固定精度 |
| 主批次已降仍 OOM | YAML 中切片与类别恢复批次、SAM 分辨率、其他进程占用 |
| 能跑但明显慢 | 日志是否回退 serial、是否在 CPU、主批次/切片批次、磁盘与重复模型启动 |
| `missing input group` | `INPUT_ROOT`、固定中文组名是否匹配，当前脚本不按数字自动找组 |
| 找不到任何序列 | `20261015_*` 日期限制、序列是否为目录、图片是否直接位于序列内 |
| 同一输入反复被处理 | 搜索范围是否包含上次输出或预览目录；是否对整个 6SKU 根目录递归运行 |
| 标注数量异常 / 文件覆盖 | 不同序列同名图片被合并；输入应按序列分别处理或预先保证唯一文件名 |
| Pose 校验过了但效果差 | 结构有效不等于识别准确；检查预览、SKU 配置、模型/后端版本和四点位置 |

`deployment/source.sha256` 记录了 75 个关键源码/配置/资源文件的摘要，按第 2 节的交付布局组织路径；不包含大模型权重摘要。复制后且尚未修改这些文件时，可在 `/data/auto_label` 下运行 `sha256sum -c autolabel/deployment/source.sha256` 核对版本。若已按目标主机修改配置，相关摘要变化属于预期，应保留修改记录。

部署通过的依据是：资源齐全、实际导入路径正确、GPU/BF16 运算通过、native batch 可用，最后在 10–20 张代表图片上运行真实推理并逐张核对。原主机上的抽样结果不能替代同事主机的部署验证。
