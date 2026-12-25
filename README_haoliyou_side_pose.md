# 好丽友「好丽友·好朋友」小面 Pose

输入目录：`/home/yhn/Desktop/data_sku/image/haoliyou`，276 张图片。
只输出印有「好丽友·好朋友」文字的**整个小面**四角，排除派图案大正面、
条码/营养表侧面和显示器画面。每盒一个实例；四点保持真实透视，
顺序沿用项目规范：`top-left`、`bottom-left`、`top-right`、`bottom-right`。

## 运行

```bash
cd /home/yhn/Documents/dzl/autolabel

# 全量，交给用户执行
bash run_haoliyou_side_pose.sh

# 复现固定随机的 30 张；优化期间始终使用这一组，没有测试其余图片
bash run_haoliyou_side_pose.sh --sample-size 30 --seed 20261110 \
  --output-dir data/haoliyou_review30/final --force

# 数量、四点顺序、JSON/YOLO 一致性及 SAM 支持检查，并生成放大复核图
/home/yhn/miniforge3/envs/locateanything/bin/python \
  tools/review_haoliyou_side.py data/haoliyou_review30/final \
  --expected-counts data/haoliyou_review30/expected_counts.json
```

默认全量输出到 `/home/yhn/Desktop/data_sku/haoliyou_side_pose_auto`。
原图目录只读；输出目录必须与原图目录分开。
支持 `--input-dir`、`--output-dir`、`--recursive`、`--sku-config`、
`--batch-size`、`--threads` 和项目原有模型路径参数。
启动脚本可从其他工作目录调用，不要求先激活 conda。

## 文件与方法

- 入口：`auto_annotate_haoliyou_side_locateanything3b_sam.py`
- 配置：`configs/sku/haoliyou/side_pose.yaml`
- 几何模块：`video_obb_pipeline/haoliyou_side.py`
- 小面参考资产：`assets/haoliyou/references.json` 和六张局部 PNG
- 复核工具：`tools/review_haoliyou_side.py`

复用已有项目的 LocateAnything-3B 加载器、多类别解析与外观门限、
SAM3 图像分割器、显存自适应批处理，以及 X-AnyLabeling 导出器。
LocateAnything 确认商品身份，SAM 确认实物归属并排除显示器。
局部图案匹配和 RANSAC 单应性定位指定小面；远景使用 SAM 轮廓内的
纹理搜索限制四角，随后拟合侧边、底边以及俯视时的小面/大面折线。
裁剪产生的局部框不会压掉整盒检测框；缺少身份支持的 SAM 实例会补做
较长的 Locate 查询。不会按待标注文件名查询数量、角点或位置。

参考资产从同一组 30 张中抽取，记录来源和 SHA256；推理排除与当前图片
同源的参考资产。它们是本包装小面的标定数据，不是通用好丽友包装模型。
`expected_counts.json` 只用于复核，推理不读取。

## 输出

- `dataset/`：原图副本与 X-AnyLabeling JSON；每盒一个辅助 OBB 和四个 point。
- `yolo_pose/`：YOLO Pose 图片、TXT、`data.yaml` 及完整/通过/待复核列表。
- `preview/`：全图叠加预览；`review/`：运行复核工具后生成的全图及角点放大图。
- `masks/`：小面平面 ID mask；`sam_masks/`：SAM 实物分割证据。
- `audit/`：逐图定位证据、参考来源、纹理分数、角点与待复核原因。
- `sample_manifest.json`：本次处理的确切图片清单。
- `summary.json`：数量、速度、显存峰值与待复核图片。
- `validation.json`：运行复核工具后的检查结果。

小面 mask 是定位后的平面，SAM mask 是模型预测的整盒实物。
OBB 仅为辅助旋转框，透视四边形由四个 point 表示。
训练前按采集序列划分 train/val；默认两者都指向 `accepted.txt`，
该列表表示可用标注，不代表已经划分好的验证集。

## 性能与续跑

默认 32 个 CPU 线程额度，CPU 几何并行 12 路，图像读取并行 16 路；
Locate batch=2、BF16/SDPA/TF32、普通查询 128 tokens，缺失实例补查 512。
Locate 和 SAM 分阶段加载；PyTorch 显存分配上限 11 GiB。
`PIPELINE_PYTHON`、`PIPELINE_THREADS`、`PIPELINE_BATCH_SIZE` 和
`PIPELINE_LOCATE_TOKENS` 可覆盖启动参数。增大 batch 可能触发项目的
自动缩批，5090 上建议使用已测试的默认 batch=2。

模型查询和 SAM 证据逐批/逐图原子缓存。中断后执行相同命令会复用匹配的
缓存；修改几何规则后可重新导出而不加载模型。缓存校验图片大小、修改时间、
类别、提示、模型及查询配置；输出清单不一致时拒绝混用输出目录。
`--force` 允许重建导出；重跑会根据当前完整清单统一更新导出及统计。

最终固定 30 张复跑：81 个小面、324 个关键点；逐图数量和结构校验通过，
全图与放大小面检查未发现漏盒、正面误标或明显角点偏移。
未复用模型缓存时完整耗时 75.14 秒，显存分配保留峰值 10.45 GiB，
分配上限 11 GiB，无 OOM。按样本速度估算，276 张约 10–15 分钟，
实际取决于需要补查的图片数量。

测试结论和性能记录保存在 `data/haoliyou_review30/final/`；只检查了指定的
30 张，其余 246 张的最终效果以全量输出和待复核列表为准。
