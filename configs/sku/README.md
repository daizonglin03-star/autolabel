# SKU 配置文件

新增 SKU 时优先新增/修改 YAML，不要修改 Python Pipeline。

最小配置：

```yaml
schema_version: 1
profile: my_skus

classes:
  - label: pepsi_classic
    prompt: Pepsi classic cola bottle with blue Pepsi logo and dark cola liquid
    aliases: [Pepsi, 百事可乐]
```

`label` 是最终 JSON / OBB 数据集中的类别名；`prompt` 是 LocateAnything 查询文本。
当前本地 LocateAnything 后端会把逗号和换行当成类别分隔符，因此 **prompt 不允许逗号或换行**，配置加载器会直接报错防止静默误识别。

可选字段：

- `display`: 显示名称，默认等于 `label`；
- `priority`: 类别优先级，默认 100；
- `aliases`: Locate 输出别名；
- `annotation_type`: 当前对象框只支持 `rotation`；
- `pose_enabled`: Pose 控制接口。**省略时默认 `true`**；只有明确不需要 Pose 的 SKU 才写 `false`；
- `pose_surface_inset`: 旧版兼容字段，继续接受但不再用于向内部缩点；
- `pose_temporal_alpha`: 默认 `0.20`，曲面 SKU 时序滤波当前帧权重；
- `pose_temporal_max_step_ratio`: 默认 `0.04`，曲面 SKU 单帧局部形变上限；
- `keypoint_face`: `fixed_face` / `large_face` / `small_face`；
- `has_keypoints` / `keypoint_mode`: 旧配置兼容字段，新配置不需要填写；
- `color_bgr`: `[B, G, R]`，用于预览，同类实例保持同色。

## Pose 四点规则

对需要 Pose 的 SKU：

```yaml
classes:
  - label: sku_a
    prompt: rectangular package with clear front face
    # pose_enabled omitted => true

  - label: sku_b
    prompt: bottle product that explicitly does not need pose
    pose_enabled: false
```

固定 keypoint 顺序：

```text
0 = top-left     左上
1 = bottom-left  左下
2 = top-right    右上
3 = bottom-right 右下
```

`pose_dataset` 会保留所有 SKU 的 OBB；默认每个 SKU 都额外出现 4 个 `point` shape，只有显式 `pose_enabled: false` 的 SKU 例外。四点不是 OBB 顶点，而是最终 SAM 主实例 **真实外包络上的严格边缘点**。可靠四边形包装使用真实透视角点；瓶/罐/袋装等 SKU 先建立随物体旋转的局部坐标系，再从局部顶部/底部寻找真实端边。因此瓶类 TL/TR 落在瓶盖/真实顶边左右端点，BL/BR 落在瓶底/真实底边左右端点，端点宽度允许显著小于瓶身宽度。只有四边形拟合和端部宽度证据都足够强时才进入四边形分支。时序平滑也在物体局部旋转坐标系内完成，降低倾斜或转动引起的抖动。点与 OBB 共享同一 `group_id`。

## Appearance sanity

这是可选的“当前视频自身外观复核”。颜色统计优先只使用 SAM 实例 mask 内像素，避免货架、邻近商品、手或夹爪污染；默认规则仍要求目标类别已经出现在该 Track 的 Locate temporal candidates 中。

支持特征：

`white, dark, red, orange, yellow, green, blue, sat_mean, val_mean`

支持操作符：

`>=, >, <=, <, ==, !=`

例子：

```yaml
appearance_sanity:
  enabled: true
  max_frames_per_track: 15
  rules:
    - target: sprite_green
      reason: green_bottle
      require_candidate: true
      all:
        - {feature: green, op: ">=", value: 0.40}
```

规则按 YAML 中的顺序执行，第一个满足条件的规则生效。可再使用：

```yaml
require_candidates: [some_label]
exclude_candidates: [confusing_label]
any:
  - {feature: red, op: ">=", value: 0.05}
  - {feature: orange, op: ">=", value: 0.20}
```

没有 appearance 规则的新 SKU 仍然可以通过 LocateAnything + temporal voting 得到标签。
