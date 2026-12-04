# 标板 zoneP / zoneMono 最终过滤

## 已确认的坐标与参数

- 标板尺寸：576 × 768 px
- pixel size：2.8 μm
- EFL：4.29 mm
- 标板坐标：X 向右、Y 向下
- `board_rotation_to_image` 指定标板到输入图的旋转角，默认顺时针 90°，支持负值和小数。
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

- `board_zone_locator.*` 负责角度换算、白图外框定位、单应变换和备用区域 mask。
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

zoneP 的四角用于建立透视映射。有效的 zoneMono ROI 取投影多边形在输入图范围内的部分，超过白图边缘但仍在图内的像素也参与检测。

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

white_gray_threshold=15
min_zonep_width_ratio=0.80
min_zonep_height_ratio=0.80
fallback_mono_mode=full_image

# 可选。用参考图四角计算白图中心和长宽比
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

draw_zonemono=1
```

白图定位保留灰度大于 `white_gray_threshold` 的像素，从最大的外部轮廓提取四角。候选框在输入图横、纵方向上的跨度分别与图宽、图高比较，默认下限均为 80%。长宽比、中心位置和四边的亮暗过渡也必须通过检查。透视变换使用与旋转后理论四边形匹配的四组点。

默认参考中心取图像中心，参考长宽比来自理论 zoneP。启用固定四角且当前图相对参考图为等比例缩放时，使用标定四角的中心和长宽比。

## 备用区域

找不到满足要求的白图外框，或投影结果无效时，按 `fallback_mono_mode` 生成备用区域。默认 `full_image` 覆盖整张输入图。选择 `half_image` 时，取旋转后的理论 zoneMono 中心相对于理论 zoneP 中心偏向的一侧。当前默认标板参数对应输入图左半幅 `x=[0,width/2)`、`y=[0,height)`。

Debug 日志记录定位来源、是否使用固定参考、回退区域及失败原因。旧版默认左半幅的设备可以显式设置 `fallback_mono_mode=half_image`。此前的 `min_registration_confidence` 和 `fallback_mono_inset_ratio` 已从配置项中移除。
