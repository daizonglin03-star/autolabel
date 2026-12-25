# Q蒂 qdi 指定小面自动 Pose

输入 `/home/yhn/Desktop/data_sku/image/qdi`，292 张原图只读。
输出 `/home/yhn/Desktop/data_sku/qdi_side_pose_auto`。

```bash
bash /home/yhn/Documents/dzl/autolabel/run_qdi_side_pose.sh
```

脚本 `auto_annotate_qdi_side_locateanything3b_sam.py`，配置 `configs/sku/qdi/side_pose.yaml`，几何模块 `video_obb_pipeline/qdi_side.py`。
沿用已有 LocateAnything-3B → SAM3 → 指定面纹理匹配 → 透视角点 → X-AnyLabeling / YOLO Pose 导出逻辑。
仅棕色 Q蒂小面，排除有饼干图案的大正面、条码顶部、屏幕画面及背景纸箱。
四个点的顺序为左上、左下、右上、右下。旋转框为辅助信息，四点保留真实透视。
支持倒置包装、多个相邻实例和高低视角；使用多尺度 SIFT、MAGSAC 单应、纹理一致性、光度配准和 SAM 边界拟合。俯视时保护小面的上折线，避免扩展到条码顶部。

固定随机测试只使用 30 张，seed=20261202，结果在 `data/qdi_review30`；逐图目视数量在 `expected_counts.json`。
共 84 个目标小面、336 个点。参考纹理均来自这 30 张中的 6 张；对参考来源图片推理时排除同源参考。
该测试用于调试和检查，没有独立人工像素级关键点真值，不能据此给出像素精度保证。

```bash
bash run_qdi_side_pose.sh --sample-size 30 --output-dir "$PWD/data/qdi_review30"
/home/yhn/miniforge3/envs/locateanything/bin/python tools/review_qdi_side.py \
 data/qdi_review30 --expected-counts data/qdi_review30/expected_counts.json
```

输出目录包括：
- `dataset/`：图像及 X-AnyLabeling JSON。
- `yolo_pose/labels/`、`yolo_pose/data.yaml`：YOLO Pose。
- `preview/`、`masks/`、`sam_masks/`：叠加图和分割结果。
- `audit/`、`summary.json`：逐图证据和汇总；`needs_review` 保留需复核项。
- `cache/`：模型证据，可中断后复用。已完成结果默认保留；修改配置后用 `--force` 重新导出。

默认 32 线程、16 个 CPU 几何任务、Locate 批量 8、256 tokens、SAM 1008、显存分配上限 28 GiB；OOM 时沿用项目批次降级逻辑。
全量日志 `logs/qdi_full.log`，并行模型预计算日志 `logs/qdi_models.log`。
`data.yaml` 默认 train/val 都指向 accepted.txt；正式训练前按拍摄序列拆分，避免相邻帧泄漏。

全量结果：292 张、783 个小面、3132 个点。结构检查无错误；16 张保留待复核标记，清单见输出 `validation.json` 或 `yolo_pose/needs_review.txt`。已通过的固定 30 张结果原样复用于全量。
