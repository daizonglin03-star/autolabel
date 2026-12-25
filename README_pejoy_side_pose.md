# 百醇 Pejoy：双饼干棒图案窄侧面四点 Pose

输入：`/home/yhn/Desktop/data_sku/image/pejoy`，当前 289 张。
仅标参考图所示的双饼干棒图案整个窄侧面，每盒一个实例。
四点保留透视，顺序沿用项目的 **TL、BL、TR、BR**。
正面、背面、顶部小盖面和显示器内的商品画面不作为标签。

## 全量命令

```bash
cd /home/yhn/Documents/dzl/autolabel
bash run_pejoy_side_pose.sh
```

默认输出：`/home/yhn/Desktop/data_sku/pejoy_side_pose_auto`。
原图目录只读，标注与图片副本保存在输出目录。
本次开发只处理固定随机的 30 张，没有运行全量。

自定义输出：

```bash
bash run_pejoy_side_pose.sh --output-dir /home/yhn/Desktop/data_sku/pejoy_side_pose_auto
```

支持 `--input-dir`、`--recursive`、`--threads`、`--batch-size`、`--sku-config`、
`--sam-resolution` 以及项目已有的模型路径参数。
入口可从其他工作目录调用，不必先激活 conda。
再次运行相同命令会复用匹配的模型缓存，重新计算几何并导出；
输出目录绑定图片清单，抽样与全量使用不同输出目录。

## 文件与流程

- `auto_annotate_pejoy_side_locateanything3b_sam.py`：入口和导出。
- `run_pejoy_side_pose.sh`：环境、线程和默认批量。
- `configs/sku/pejoy/side_pose.yaml`：SKU、SAM、参考与显存配置。
- `video_obb_pipeline/pejoy_side.py`：指定窄面识别、透视匹配与边缘细化。
- `assets/pejoy/references.json` 和局部 PNG：17 个窄侧面参考。
- `tools/review_pejoy_side.py`：数量、分组、点序、JSON/YOLO 一致性和模型支持检查。

沿用项目的 LocateAnything-3B 原生 CUDA 批处理、SAM3 图像分割、
X-AnyLabeling JSON 与 YOLO Pose 导出接口。
LocateAnything 确认商品身份，SAM 提供实物区域及屏幕排除证据。
SIFT 多实例单应性匹配确定指定小面；远景在实际 SAM 区域内进行限分辨率纹理搜索，
再用透视配准和当前图像边缘细化四角。金黄色棒状区域只用于提出搜索区域。
每个输出小面均须有 Locate 检测支持和至少 90% 的 SAM 区域支持。
少数缺失身份确认会批量补做局部查询，并按需扩大上下文。

参考来自固定 30 张中的 12 张，记录源图和 SHA256。
处理某张源图时排除该图提供的全部参考；模型推理不读取预期数量或逐图角点表。
标定生成器为 `data/pejoy_review30/calibrate_references.py`，不会在标注时执行。

## 已完成的 30 张验证

种子 `20261111`；图片清单为 `data/pejoy_review30/sample_manifest.json`。
包括 1～4 盒组合、远近景、斜视与俯视。目视共 **74 盒**。
最终 `data/pejoy_review30/cold_validation/`：

- 30/30 张数量及导出检查通过，74 个窄侧面、296 个点，待复核项为 0。
- 全部 74 个侧面的放大图已检查，未发现明显正面误标、跨盒或顶盖扩张。
- 无缓存完整复跑的四点坐标与已检查的 `final/` 一致，最大坐标差 0 像素。
- 程序计时 69.58 秒，含启动实测 72.73 秒；模型 58.21 秒，几何 10.72 秒。
- Torch 峰值已分配 10.81 GiB，预留 11.00 GiB；
  `nvidia-smi` 实测标注进程峰值 **11842 MiB / 11.564 GiB**，OOM 重试 0 次。
- 按这一批估计全量约 11～15 分钟，随盒数、场景及同时运行的任务变化。

详细记录：`validation.json`、`visual_review.json`、`summary.json`，
以及 `data/pejoy_review30/gpu_process_memory.json`。
`review/contact_*.jpg` 是整图汇总，`review/corners_*.jpg` 是逐盒放大图。
这 30 张参与了标定和调参，属于回归检查；目视检查不等于逐像素角点真值测量，
未测试的其余图片需留意输出中的待复核清单。

复现同一批 30 张：

```bash
bash run_pejoy_side_pose.sh --sample-size 30 --seed 20261111 \
  --output-dir data/pejoy_review30/cold_validation

/home/yhn/miniforge3/envs/locateanything/bin/python \
  tools/review_pejoy_side.py data/pejoy_review30/cold_validation \
  --expected-counts data/pejoy_review30/expected_counts.json
```

新输出目录会重新推理；已存在的目录会复用有效缓存。

## 输出与性能

- `dataset/`：图片副本与 X-AnyLabeling JSON，类别 `pejoy`；每盒一个辅助 rotation 框及四个 point。
- `yolo_pose/`：YOLO Pose 图片、标签、`data.yaml`、`accepted.txt`、`needs_review.txt`。
- `preview/`：逐图叠加预览；`audit/`：参考、匹配分数、四角和模型支持。
- `masks/`：输出窄侧面 ID mask；`sam_masks/`：对应的实际 SAM 分割证据。
- `cache/`：逐批定位与逐图实例缓存；`summary.json`：速度、显存与待复核图片。

32 线程额度，CPU 几何最多 12 路并行，Torch 16 线程；Locate batch=2。
Locate 和 SAM 分阶段加载，BF16/SDPA/TF32，SAM 分辨率 1008，Torch 分配器上限 11 GiB。
原生 Locate 批处理支持 OOM 自动缩批。
可通过 `PIPELINE_PYTHON`、`PIPELINE_THREADS`、`PIPELINE_BATCH_SIZE`、
`PIPELINE_LOCATE_TOKENS` 覆盖启动参数；5090 推荐已实测的默认值。

`accepted.txt` 表示通过自动条件；`needs_review.txt` 列出证据不足的图片。
`data.yaml` 的 train/val 默认均指向 accepted.txt 以便检查导出，训练前按采集序列划分。
