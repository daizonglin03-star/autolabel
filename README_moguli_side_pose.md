# 蘑古力指定窄侧面 Pose

输入：`/home/yhn/Desktop/data_sku/image/moguli`，286 张。
只标示例中带绿色竖排文字的小面，每盒四个真实透视角点；排除卡通人物大正面、
顶盖、背面和屏幕中的商品图像。点顺序沿用项目：TL、BL、TR、BR。

## 全量运行

```bash
cd /home/yhn/Documents/dzl/autolabel
bash run_moguli_side_pose.sh
```

不需要先激活 conda，也可以从其他目录用启动脚本的绝对路径运行。
默认输出：`/home/yhn/Desktop/data_sku/moguli_side_pose_auto`。
原图目录只读，输出目录必须与原图目录分开。

复现本次固定随机 30 张及复核：

```bash
bash run_moguli_side_pose.sh --sample-size 30 --seed 20261111 \
  --output-dir data/moguli_review30/final --force
/home/yhn/miniforge3/envs/locateanything/bin/python \
  tools/review_moguli_side.py data/moguli_review30/final \
  --expected-counts data/moguli_review30/expected_counts.json
```

## 文件

- 入口：`auto_annotate_moguli_side_locateanything3b_sam.py`
- YAML：`configs/sku/moguli/side_pose.yaml`
- 几何：`video_obb_pipeline/moguli_side.py`
- 小面标定：`assets/moguli/references.json`、六张局部 PNG、`provenance.json`
- 检查：`tools/review_moguli_side.py`

复用项目的 LocateAnything-3B 原生批处理、SKU 解析、SAM3 图像分割、
X-AnyLabeling 与 YOLO Pose 导出。模型依次加载，避免同时占用显存。
Locate 确认商品身份，SAM 确认实物支持；小面纹理匹配和单应性定位指定面。
远景使用 SAM 内的纹理搜索和 ECC 对齐；强反光时使用清晰的上半部图案，
结合 SAM 上下轮廓与附近真实直线拟合完整边界。不会按文件名查表生成位置或数量。
独立 SAM 实物没有可靠小面时，会进入待复核列表，避免静默丢失。

六张标定资产只取自这组 30 张。每次推理排除与当前图片同源的所有参考，
来源和 SHA256 已记录。它们针对这款包装；`expected_counts.json` 只用于复核，
推理不读取。未对其余 256 张运行模型或检查标注。

## 输出

- `dataset/`：图片副本和 X-AnyLabeling JSON，每实例一个辅助 OBB 和四个 point。
- `yolo_pose/`：图片、TXT、`data.yaml`、`all.txt`、`accepted.txt`、`needs_review.txt`。
- `preview/`：全图叠加；`review/`：复核工具生成的全图和四角放大图。
- `masks/`：所选小面 ID mask；`sam_masks/`：SAM 实物分割支持。
- `audit/`：逐实例模型支持、参考来源、匹配分数、角点、待复核原因。
- `cache/`：可续用的模型预测；`sample_manifest.json`：确切处理清单。
- `summary.json`：本次运行统计；`runtime_benchmark.json`：无模型缓存的性能记录。
- `validation.json`：数量、四点顺序、JSON/YOLO 一致性、真实 SAM 支持及参考来源检查。

OBB 仅作辅助框，透视四边形由四个 point 表示。
训练前按采集序列划分 train/val；默认二者指向 `accepted.txt`，尚未划分验证集。

## 实测与性能

最终固定 30 张无模型缓存复跑：78 个小面、312 个点、30/30 逐图数量一致，
结构、SKU、模型支持、同源参考排除校验均通过，待复核数为 0。
已检查全图及全部小面角点放大图，未发现漏盒、正面/屏幕误标或明显角点偏移。
这是图像分辨率下的人工目视复核，并非独立真值测得的像素误差认证。

RTX 5090，batch=4，32 个 CPU 线程额度、几何并行 12 路、Torch 16 线程，
BF16/SDPA/TF32，192 tokens，SAM 分辨率 1008。最终实测 61.35 秒；
PyTorch 显存分配峰值 13.70 GiB、保留峰值 14.20 GiB，分配上限 18 GiB，无 OOM。
按样本速度估计 286 张约 10 分钟；额外模型补查较多时会更久。

支持 `--input-dir`、`--output-dir`、`--recursive`、`--sku-config`、`--threads`、
`--batch-size` 及项目已有模型路径参数。`PIPELINE_PYTHON`、`PIPELINE_THREADS`、
`PIPELINE_BATCH_SIZE`、`PIPELINE_LOCATE_TOKENS` 可覆盖默认值。

相同命令重跑会复用匹配缓存并重新导出；图片、模型或配置改变会使相应缓存失效。
输出目录绑定输入清单，30 张测试目录不能直接用于全量；默认全量目录与测试目录分开。
