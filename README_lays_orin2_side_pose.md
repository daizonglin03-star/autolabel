# 蓝色乐事 lays_orin2：侧面四点 Pose v2

入口：`run_lays_orin2_side_pose.sh`；配置：`configs/sku/lays_orin2/side_pose.yaml`。
输入默认为 `/home/yhn/Desktop/data_sku/image/lays_orin2`，371 张；输出默认为
`/home/yhn/Desktop/data_sku/lays_orin2_side_pose_auto`。

全量运行（本轮没有运行全量）：

```bash
cd /home/yhn/Documents/dzl/autolabel
bash run_lays_orin2_side_pose.sh
```

已存在的匹配 LocateAnything / SAM 实例缓存会自动复用，所有侧面几何、JSON、
YOLO 标签和预览都会按 v2 重新计算并更新。无需删除缓存，也无需 `--force`。
原数据目录不写入标注。开始导出时会打印 `[SIDE-V2]`。

v2 针对用户的三张示例修正了两类实际错误：

- 取消旧版沿两条长边无限延伸、再最大化整袋轮廓面积的处理。侧面上下角点终止于
  侧面折线端点，不再向顶部尖角、热封边或底部封口扩张。
- 重标 18 个参考面的实际折线，收回混入正面薯片图案或背面文字的范围；补充用户
  示例的 6 个参考面。整袋配准前用红色商标的位置筛选朝向，减少变形包装跨面误配。

仍复用项目的 LocateAnything-3B 批处理、SAM3（1008 分辨率）、实例去重、显示器
排除、SIFT / 双向稠密光流和 JSON / YOLO Pose 导出。SAM 约束物理袋体归属，
**四条有限折边**决定侧面范围；SAM 只允许向侧面内部裁切。极窄侧面在封口处变窄时，
仅在这个有限范围内向内寻找可见端点，不向相邻宽面补足面积。

类别 `lays_blue`。每袋输出一个可见窄侧面，四点顺序沿用项目 **TL、BL、TR、BR**，
保留透视。X-AnyLabeling 同组的 rotation 为辅助框，四个 point 是实际 Pose 角点。

当前参考为 `assets/lays_orin2/side_folds_v2.json`，来源、原图 SHA256、归一化矩阵
和标定点在 `side_folds_v2_provenance.json`。预测时排除来自当前原图的**全部**参考，
不按文件名或预期袋数直接生成坐标。

本轮仅复测 30 张：用户三张示例 + 上轮随机样本中的 27 张。清单为
`data/lays_orin2_review30_v2/selection.json`，目视数量为 **82 袋**。
最终结果在 `data/lays_orin2_review30_v2/result/`：

- **30 张、82 袋、328 个点**，数量、结构、点序、模型证据检查全部通过，自动待复核项为 0。
- 328 个角点均在对应 SAM 实例内，最大越界距离 0 像素；相对有限侧面初始范围的
  向外越界不足 0.5 像素，为轮廓栅格化取整误差。检查允许 1 像素误差。
- 逐袋检查了 6 张角点放大汇总；用户示例对比图为
  `review/user_examples_before_after.jpg`，左侧 v1，右侧 v2。
- 复用 30 张已有模型证据缓存的完整重算耗时 **16.42 秒**，其中几何及导出 15.74 秒。
  这不是无缓存的模型推理耗时。旧版相同模型配置的无缓存实测峰值预留显存 10.79 GiB。
- 3 项回归测试验证了封口和宽面不能扩大侧面、遮挡只向内裁切、极窄侧面不向宽面扩张。

这些图片参与参考标定和优化，因此属于回归检查，不能当作独立泛化精度测试。
自动检查不能证明所有柔性包装折线和角点逐像素准确，尤其是反光、遮挡及折叠处。

复现当前 30 张及检查：

```bash
cd /home/yhn/Documents/dzl/autolabel
bash run_lays_orin2_side_pose.sh \
  --input-dir data/lays_orin2_review30_v2/input30 \
  --sample-size 30 --seed 20261110 \
  --output-dir data/lays_orin2_review30_v2/result
/home/yhn/miniforge3/envs/locateanything/bin/python \
  tools/review_lays_orin2_side.py data/lays_orin2_review30_v2/result \
  --expected-counts data/lays_orin2_review30_v2/expected_counts.json
/home/yhn/miniforge3/envs/locateanything/bin/python -m unittest tests.test_lays_blue_side
```

输出的 `dataset/` 包含图片副本和 X-AnyLabeling JSON，`yolo_pose/` 包含 YOLO Pose
图片、标签和 `data.yaml`。`preview/` 为逐图预览；`audit/` 保存模型分数、参考及折线
依据；`sam_masks/` 为袋体实例，`masks/` 为侧面区域。`summary.json` 记录耗时与
待复核图片，复核工具生成 `validation.json` 和 `review/` 汇总图。

默认 Locate batch 2，PyTorch 分配器上限 **11.5 GiB**，两个模型顺序加载，
Torch 16 线程、CPU 几何最多 24 并行、OpenBLAS 单线程。发生批量 OOM 时自动减半重试。
可用 `PIPELINE_PYTHON`、`PIPELINE_THREADS`、`PIPELINE_BATCH_SIZE` 覆盖启动参数。
默认批量按显存预算测试，不建议直接增大。

`accepted.txt` 表示通过自动检查；`needs_review.txt` 汇总证据不足的图片。
默认 `data.yaml` 的 train / val 都指向 `accepted.txt`，供检查导出；训练前按采集序列划分。
