# Oreo1 盒装窄侧面 Pose 标注

输入：`/home/yhn/Desktop/data_sku/oreo1`（346 张原始 PNG）。
默认输出：`/home/yhn/Desktop/data_sku/oreo1_side_pose_auto`。

```bash
# 固定随机 30 张；后续优化仍使用同一组样本
bash run_oreo1_side_pose.sh --sample-size 30 --seed 20261104 \
  --output-dir data/oreo1_review30/final

# 全量
bash run_oreo1_side_pose.sh

# 结构、几何、导出一致性检查及预览总图
/home/yhn/miniforge3/envs/locateanything/bin/python \
  tools/review_oreo1_side.py /home/yhn/Desktop/data_sku/oreo1_side_pose_auto
```

入口为 `auto_annotate_oreo1_side_locateanything3b_sam.py`，配置为
`configs/sku/oreo1/side_pose.yaml`，侧面几何模块为
`video_obb_pipeline/oreo_side.py`。使用项目已有 LocateAnything-3B 适配器、
检测门限、SAM3 裁剪分割重试与 X-AnyLabeling 导出。

LocateAnything 确认商品身份；SAM3 确认实物实例及侧面区域归属；侧面图案
特征匹配、RANSAC 单应性和有位移限制的直线边缘拟合确定同一侧面的四个角。
不会把整盒外轮廓、顶面或正面四角当作侧面 Pose。图案匹配恢复的漏检侧面
必须另外通过批量 LocateAnything 裁剪识别；屏幕区域经 SAM 排除。

`assets/oreo1/references.json` 与同目录五张局部参考图是本 SKU 的侧面标定资产，
均从固定 30 张样本中选取，涵盖正视、窄视角、俯视、左转与右转。
运行时只读取这些局部参考资产，不按待标注图片文件名查询角点或数量。
换 SKU、包装或指定侧面时应重新建立参考资产。

输出：

- `dataset/`：原图副本及 X-AnyLabeling JSON，每实例一个侧面 OBB 和四个 point。
- `yolo_pose/`：YOLO Pose 图片、TXT、`data.yaml` 和 `all.txt`。
- `preview/`：侧面平面、四点名称与实例叠加图。
- `masks/`：侧面平面实例 ID mask；`sam_masks/`：对应 SAM 实物分割证据。
- `audit/`：每实例的检测验证、参考来源、匹配点数、重投影误差、SAM 分数与覆盖率。
- `summary.json`：完整数量统计及待复核图片；`validation.json`：校验结果。
- `review/`：运行复核工具后生成的索引预览总图。

点名与顺序沿用项目规范：`top-left`、`bottom-left`、`top-right`、`bottom-right`。
Pose 四点保留透视形状，OBB 是侧面平面的最小旋转包围矩形。
侧面 mask 是已定位平面，不应误认为 SAM 原始分割。四点可能位于整盒 SAM
内部的面间棱线上，这符合只标侧面的要求。

默认 32 个 CPU 线程、Locate batch=16、CUDA BF16/SDPA/TF32；CPU 特征匹配
并行 12 路，图像读入并行 16 路。模型分阶段加载以降低显存峰值。
`PIPELINE_THREADS`、`PIPELINE_BATCH_SIZE`、`PIPELINE_PYTHON` 可覆盖默认值。
启动前要求至少 10GiB 空闲显存；32GB 5090 机器建议留出 20GB。

原始图片不写标注，已输出的 JSON 默认跳过，`--force` 可重新导出。
Locate 缓存校验类别、模型、输入路径和修改时间。
YOLO 配置的 train/val 暂时都指向完整标注列表；训练前需要自行划分，
避免把相邻采集帧作为独立验证数据。
