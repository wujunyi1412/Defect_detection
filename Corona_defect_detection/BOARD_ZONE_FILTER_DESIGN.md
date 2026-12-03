# 标板 zoneP / zoneMono 最终过滤

## 已确认的坐标与参数

- 标板尺寸：576 × 768 px
- pixel size：2.8 μm
- EFL：4.29 mm
- 标板坐标：X 向右、Y 向下
- 标板顺时针旋转 90°后对应输入图方向，不自动尝试镜像
- zoneP：中心 `(0.04°, 0.26°)`，宽高 `(21.0°, 27.5°)`
- zoneMono：中心 `(0°, 6.85°)`，宽高 `(20.8°, 14.5°)`

角度按针孔模型换算为标板像素：

```text
pixel_pitch_mm = pixel_size_um × 0.001
u = board_width_px  / 2 + efl_mm × tan(theta_x) / pixel_pitch_mm
v = board_height_px / 2 + efl_mm × tan(theta_y) / pixel_pitch_mm
```

矩形四条边的角度分别换算，避免把角度宽高当成线性像素距离。

## 模块划分

- `board_zone_locator.*`：角度换算、zoneP 图像定位、固定四角先验、单应变换和左半幅回退 mask。
- `board_zone_filter.*`：按 zoneMono 裁剪缺陷 mask，重算几何、面积和对比度，再复检类别阈值。
- `result_builder.*`：只负责把最终过滤插入现有结果链并决定 OK/NG。
- `overlay_renderer.*`：先画蓝色 1 px zoneMono 边界，再画缺陷。

标板参数由现有配置模块读取，不在运行时读取 `aa_fov_dana.txt`。

## 处理顺序

```text
YOLO / PatchCore 各自基础过滤
  → PatchCore/YOLO IoU 相互抑制（保持原逻辑）
  → AA
  → IQT
  → zoneMono mask 裁剪、属性重算、类别阈值复检
  → 根据 zoneMono 内剩余缺陷决定 OK/NG
  → 类别名映射与绘图
```

zoneMono 是最后一道业务 ROI。缺陷自身 mask 与 zoneMono 只要有一个像素相交，就保留交集并重算；完全不相交则移除。类别和模型置信度继承原结果。PatchCore 全图 mask 会先限制到该条明细的框内，避免其他连通域串入。

开启过滤诊断时，zoneMono 内因重算后的类别阈值而被过滤的缺陷仍按现有规则画绿色；zoneMono 外的候选不画。诊断文字沿用正常检出格式，不增加过滤原因。

## 配置

```ini
[board_zone_filter]
enabled=0
board_width_px=576
board_height_px=768
efl_mm=4.29
pixel_size_um=2.8
board_rotation_to_image=90

zonep_center_x_deg=0.04
zonep_center_y_deg=0.26
zonep_width_deg=21.0
zonep_height_deg=27.5
zonemono_center_x_deg=0.0
zonemono_center_y_deg=6.85
zonemono_width_deg=20.8
zonemono_height_deg=14.5

min_registration_confidence=0.80
fixed_calibration_enabled=0
fixed_calibration_image_width=0
fixed_calibration_image_height=0
# 输入图坐标，顺序 TL、TR、BR、BL
fixed_zonep_corner_0_x=0
fixed_zonep_corner_0_y=0
fixed_zonep_corner_1_x=0
fixed_zonep_corner_1_y=0
fixed_zonep_corner_2_x=0
fixed_zonep_corner_2_y=0
fixed_zonep_corner_3_x=0
fixed_zonep_corner_3_y=0

# 定位失败时 Mono=输入图左半幅；0 不收缩，0.05 表示四边各收缩 5%
fallback_mono_inset_ratio=0.0
draw_zonemono=1
```

固定四角只作为定位先验，并且只允许输入图相对参考图等比例缩放；宽高比例、裁剪或相机位置变化时不复用。zoneP 定位失败时不再通过固定四角投影标板 Mono，而是直接使用输入图左半幅，因为标板下方 Mono 经顺时针 90°旋转后对应输入图左侧。

`fallback_mono_inset_ratio=0` 时左半幅完整范围为 `x=[0,width/2)`、`y=[0,height)`。设置为 `0.05` 时，分别按左半幅宽度和整图高度从四条边各缩进 5%。固定四角可以不配置，但配置后对白区倾斜和残缺的定位更稳定。

## 定位范围与风险

当前图像定位同时尝试亮区域、暗区域和边缘轮廓。配置固定标定后，固定 zoneP 四角同时作为本帧定位先验：完整且与先验一致的四边形用于恢复旋转和透视；白区部分变黑或残缺时，只在四条预测外边附近拟合可见边，并用这些边小幅修正固定四角。图像中部的黑白分界线不会被当作 zoneP 外边。有效外边少于两条、偏转超过 15°、面积变化超过 30%或角点偏移过大时，放弃本帧修正并使用左半幅 Mono。

真实上线前应至少离线验证：正常白区、暗投影、倾斜、边缘残缺、全黑，以及实际使用的全部输入分辨率。Debug 日志会记录使用普通定位、固定先验定位还是左半幅回退及其置信度。
