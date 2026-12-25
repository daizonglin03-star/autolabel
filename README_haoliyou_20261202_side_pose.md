# 好丽友 2026-12-02 数据自动 Pose

输入：`/home/yhn/Desktop/data_sku/image/haoliyou`，261 张。
只标印有「好丽友·好朋友」的小面，排除派图大正面、条码面和显示器内的图片。
四点顺序：左上、左下、右上、右下；每盒另有项目原有的辅助旋转框。

运行：

```bash
bash /home/yhn/Documents/dzl/autolabel/run_haoliyou_20261202_side_pose.sh
```

输出：`/home/yhn/Desktop/data_sku/haoliyou_20261202_side_pose_auto`。
`dataset/` 为 X-AnyLabeling 图像及 JSON，`yolo_pose/` 为 YOLO Pose TXT 与 YAML，
`preview/` 为叠加图，`audit/` 为逐图证据，`summary.json` 为统计。
原图只读；同命令支持中断续跑，修改规则后加 `--force` 重导出。
训练前需要按采集序列划分 train/val；默认 accepted.txt 不代表独立验证集。

入口：`auto_annotate_haoliyou_side_locateanything3b_sam.py`。
配置：`configs/sku/haoliyou/side_pose_20261202.yaml`。
沿用项目 LocateAnything-3B + SAM3：商品识别、分割证据、小面纹理定位、透视四角及边线拟合。
增加倒置文字支持和窄面搜索，对俯视大角度使用光度配准和红色折线约束。
参考来自固定的 30 张，推理排除与当前图片同源的参考；推理不读取 expected_counts.json。

本次仅使用 seed=20261202 的同一组随机 30 张反复测试，未扩大测试集。
最终无模型缓存的完整复跑：30 张、69 个小面、276 个关键点，数量及格式检查全部通过。
复跑耗时 103.78 秒，GPU 分配峰值 15.03 GiB，无 OOM；32 线程额度、16 路几何、Locate batch=6。
逐实例放大图检查了目标面与四角；这是该 30 张的视觉复核，不是全数据集逐点真值精度测量。
测试记录：`data/haoliyou_20261202_review30/final/validation.json`，
预览：同目录 `review/`，完整冷跑日志：`data/haoliyou_20261202_review30/resume_final_cold.log`。
旧 README_haoliyou_side_pose.md 的 276 张和 81 实例属于旧批次，不作为本批次结果。

全量日志：`data/haoliyou_20261202_full.log`。
进程、命令、恢复说明：`data/haoliyou_20261202_run.json`，恢复前先核对 PID。
最终全量检查：

```bash
/home/yhn/miniforge3/envs/locateanything/bin/python tools/review_haoliyou_side.py \
 /home/yhn/Desktop/data_sku/haoliyou_20261202_side_pose_auto
```

全量自动检查只检查模型支持和格式；待复核记录须单独查看，不能视为逐图人工确认。

全量结果：261 张、657 个小面、2628 个点，254 张自动通过、7 张待复核；耗时525.08秒。
详见 `data/haoliyou_20261202_full_report.md` 与输出目录 `needs_review.csv`。
这些待复核项表示可能漏标，不能将全量自动结果描述为全部精确通过。
