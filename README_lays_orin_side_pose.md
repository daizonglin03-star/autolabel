# 乐事原味：完整窄侧面 Pose 自动标注

入口为 `run_lays_orin_side_pose.sh`，配置为 `configs/sku/lays_orin/side_pose.yaml`。
输入默认 `/home/yhn/Desktop/data_sku/lays_orin`，共 386 张；输出默认
`/home/yhn/Desktop/data_sku/lays_orin_side_pose_auto`。不会写入原数据目录。

正反两侧窄面均可，每袋输出一个可见窄面的四点。宽正面和宽背面不作为替代。
四点在 JSON / YOLO Pose 中按 **TL、BL、TR、BR** 排列，保留透视，不能当成普通矩形四角。

处理流程复用项目原有 LocateAnything-3B 检测、SAM3 商品实例分割、显示器排除和 X-AnyLabeling 导出。
局部纹理匹配与整袋参考对齐确定侧面位置；可见轮廓、印刷图案和折线约束补足覆盖范围。
最终选四角时最大化所覆盖的可见侧面面积，避免只取中部窄带，也避免为了追封口尖端而把整个四边形收窄。
输出的侧面 mask 是四点生成的多边形；`sam_masks/` 才是 SAM3 的整袋实例证据。

固定测试仅使用随机种子 20261104 抽出的同一组 30 张，清单见
`data/lays_orin_review30/sample_manifest.json`。人工目视数量为 88 袋；最新自动输出为
88 个实例、352 个点，数量、点序、模型证据和导出结构检查通过。
**这些检查不代表 30 张的所有角点已经逐像素正确。柔性包装的折线边界仍需对照预览复核，当前结果应视作自动标注草稿。**

参考资产位于 `assets/lays_orin/`，从这 30 张中的可见窄面人工标定而来，未另用额外测试图片。
处理任意图片时均排除该图片本身来源的参考，不按文件名回填坐标或数量。
这组图片用于标定与回归检查，不能作为独立泛化精度评估集。
参考来源与文件 SHA256 记录在 `assets/lays_orin/provenance.json`。

复现同一组 30 张：

```bash
cd /home/yhn/Documents/dzl/autolabel
bash run_lays_orin_side_pose.sh \
  --sample-size 30 --seed 20261104 \
  --output-dir data/lays_orin_review30/final

/home/yhn/miniforge3/envs/locateanything/bin/python \
  tools/review_lays_orin_side.py data/lays_orin_review30/final \
  --expected-counts data/lays_orin_review30/expected_counts.json
```

复核材料：

- `final/preview/`：30 张完整预览。
- `final/review/contact_01.jpg` 至 `contact_03.jpg`：整图汇总。
- `final/review/corners_01.jpg` 至 `corners_06.jpg`：88 袋逐袋放大图。
- `final/review/coverage_comparison_150940.jpg`：用户指出图片的覆盖修正对比。
- `final/audit/`：每袋参考、模型得分、几何来源和范围补全记录。
- `final/validation.json`：数量和结构校验，不是角点真值评估。

全量命令如下；本次未运行全量：

```bash
cd /home/yhn/Documents/dzl/autolabel
bash run_lays_orin_side_pose.sh
```

主输出 `dataset/` 为图片副本与 X-AnyLabeling JSON；同时导出 `yolo_pose/images`、
`labels`、`data.yaml` 和清单。`accepted.txt` 表示自动检查通过，并不表示人工确认正确；
`needs_review.txt` 汇总无法可靠定位或补全的图片。自动流程无法发现所有漏检和错面，仍须抽查。
训练前应按采集序列另划分 train / val；默认 `data.yaml` 的两个入口均为 `accepted.txt`，只用于检查导出。

性能默认 Locate batch **8**、Torch 32 线程、24 个 CPU 几何任务并行，OpenBLAS 单线程以避免嵌套抢占。
旧版 batch 16 在全量任务的部分批次可能因临时 logits 张量过大而 OOM；空闲显存预检无法保证运行峰值。
现已为原生 Locate 批处理加入 OOM 自动减半重试（8→4→2→1），同一模型后续批次沿用降低后的上限。
重试保持输入顺序与完整性，覆盖整图检测、恢复查询和 SAM 实例的 Locate 裁剪复核；单张仍 OOM 时保留原始异常退出。
不会通过降低 SAM 分辨率或减少生成 token 数来控制显存。

检测主查询每批完成就写入 `cache/locate_primary_results.json`，与最终恢复结果缓存分开；
完成 SAM 与必要 Locate 复核的图片逐张写入 `cache/instances/`。
中断后直接重跑同一命令即可复用匹配模型、配置与原图状态的缓存，不需要清空输出目录。
原始模型证据缓存在输出目录；修改角点逻辑后可只重算几何，30 张约 8 秒。
模型未缓存时要求至少 27 GiB 空闲显存，显存不足会在加载模型前退出并保留已有输出。
2026-11-05 修复后仅对原先固定的 30 张做无缓存完整重测，记录见
`data/lays_orin_review30/oom_fix_batch8_cold/summary.json`：
耗时 **68.47 秒**（模型 60.90 秒、几何导出 7.57 秒），峰值 PyTorch 显存 **17.31 GiB**，
缓存命中为 0、OOM 重试为 0，输出 88 个实例、352 个点，数量与结构校验通过。
这个显存峰值仅代表这组样本；全量中的更难批次由自动减半机制处理。
旧 batch 16 的同组测试为 61.75 秒、25.32 GiB；两次记录来自不同时刻，并非严格性能基准。
不要把缓存重算时间视作完整推理速度，也不要把数量与结构通过视作角点精度认证。
修复后的预览位于 `oom_fix_batch8_cold/preview/`，逐袋复核图位于该目录的 `review/`。

可通过 `PIPELINE_THREADS`、`PIPELINE_BATCH_SIZE` 和 `PIPELINE_PYTHON` 覆盖运行参数。
如需固定较低起始批量，可用 `PIPELINE_BATCH_SIZE=4 bash run_lays_orin_side_pose.sh`。
