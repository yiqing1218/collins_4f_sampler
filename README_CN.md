# Collins 4F 复振幅沿程采样器（任意位置圆孔 + ASM 对照版）

该项目模拟理想薄透镜 4F 系统，并在 `z=0...200 mm` 之间以 `10 mm` 间隔输出 21 个复振幅平面。

默认物理系统：

- 输入：1000×1000 固定测试图；图像定义为**强度**，复场振幅为其平方根。
- 输入相位：**平面相位，严格为 0**。
- 波长：532 nm。
- 输入像素间距：2 μm。
- 两个理想薄透镜：`f = 50 mm`。
- Lens 1：50 mm；Fourier plane：100 mm；Lens 2：150 mm；image plane：200 mm。
- 基础传播：ABCD + Collins/LCT。

本版新增两个功能：

1. **虚像反向传播**：先传播到第一透镜并完成透镜相位调制，再从 `lens1_after` 复场向负 z 方向传播到指定虚像位置。
2. **空间任意位置圆孔滤波**：圆孔可放在 `z=0...4f` 的任意固定轴向位置，并可设置直径和横向位置；随后从过滤后的复场继续传播。
3. **ASM 对照链路**：以 `ASM → Lens 1 phase → ASM → Lens 2 phase → ASM` 独立计算，并在像面给出与 Collins 的复场误差和绝对功率对照。

---

## 1. 虚像反向传播

配置：

```json
"virtual_image": {
  "enabled": true,
  "distance_from_lens_m": 0.05,
  "output_pixel_pitch_m": null
}
```

定义：

- 第一透镜位于 `z=f`。
- 程序先得到**刚经过第一透镜后的复场** `U_L1+`。
- 然后使用负传播距离：

\[
P(-d_v)=
\begin{bmatrix}
1 & -d_v\\
0 & 1
\end{bmatrix}
\]

计算：

\[
U_{virtual}=\mathcal{C}_{P(-d_v)}\{U_{L1+}\}.
\]

如果 `output_pixel_pitch_m = null`，程序使用该负传播 Collins 变换的自然采样；如果填入正数，则使用可微的 Bluestein/Chirp-Z scaled Collins 计算到指定物理像素间距。

输出目录：

```text
virtual_image/
├─ complex_field.npy
├─ amplitude_raw.npy
├─ amplitude_float32.tiff
├─ amplitude.png
├─ phase_raw.npy
├─ phase.png
├─ x_m.npy
└─ metadata.json
```

`metadata.json` 会记录：负传播距离、虚像全局 z 坐标、输入/输出 pixel pitch、FOV、总功率与运行时间。

---

## 2. 空间任意位置圆形孔径滤波

配置：

```json
"fourier_aperture": {
  "enabled": true,
  "position_z_m": 0.075,
  "diameter_m": 0.004,
  "center_x_m": 0.0,
  "center_y_m": 0.0,
  "downstream_sampling_mode": "natural"
}
```

圆孔定义：

\[
A(x,y)=
\begin{cases}
1, &(x-x_c)^2+(y-y_c)^2\le (D/2)^2,\\
0, &\text{otherwise}.
\end{cases}
\]

其中：

- `position_z_m`：圆孔相对输入面的轴向坐标，必须在 `0...4f`；例如 `0.075` 表示 75 mm；
- `diameter_m`：圆孔直径；
- `center_x_m`：圆心 x 偏移；
- `center_y_m`：圆心 y 偏移。

未填写 `position_z_m` 时，为兼容旧配置，默认仍放在 Fourier 面 `z=2f`。`fourier_aperture` 是保留的旧配置名；它现在实际表示可移动的圆孔。

程序保存过滤前和过滤后的完整复场：

```text
fourier_filter/
├─ mask.npy
├─ mask.png
├─ before_filter_complex.npy
├─ after_filter_complex.npy
├─ before_filter_amplitude_raw.npy
├─ after_filter_amplitude_raw.npy
├─ before_filter_phase_raw.npy
├─ after_filter_phase_raw.npy
├─ before_filter_amplitude.png
├─ after_filter_amplitude.png
├─ before_filter_phase.png
├─ after_filter_phase.png
└─ metadata.json
```

`metadata.json` 还会给出圆孔的实际三维位置、采样尺寸以及功率透过率：

\[
\eta_P=\frac{P_{after}}{P_{before}}.
\]

### 为什么滤波后不能再用一个全局 ABCD 矩阵？

圆孔是空间截断：

\[
U_F'(x,y)=A(x,y)U_F(x,y),
\]

它不是 first-order ABCD 元件，因此 `Input → Image` 不再能合并成一个单独 LCT。

程序采用：

\[
\boxed{
Input \rightarrow Collins_{0\rightarrow z_a} \rightarrow Aperture \rightarrow Collins_{z_a\rightarrow z}
}
\]

其中 `z_a` 是圆孔位置。每一个 `z>z_a` 平面都**直接从同一个 filtered aperture field 计算**，不会从上一个采样平面继续传播，因此不会累计逐帧数值误差。

圆孔的复振幅操作严格为：

\[
U_{after}(x,y)=A(x,y)U_{before}(x,y).
\]

因此圆内完整保留原振幅和相位；圆外复场严格为零，即振幅为零，外部相位没有物理定义且不会保留。

---

## 3. 关于滤波后的物理采样尺寸

默认：

```json
"downstream_sampling_mode": "natural"
```

即从 Fourier plane 到每个后续位置使用该段 Collins/LCT 的自然输出采样：

\[
\Delta x_{out}
=\frac{\lambda |B|}{N\Delta x_{in}}.
\]

这保证离散 Collins 变换稳定并保持功率。由于硬孔径把系统分成两段，`z=100 mm` 之后的数值表示网格可能与“未滤波时从输入面直接一次传播”的网格不同，尤其是刚离开 Fourier plane 的位置。

这不是光场“突然缩小”，而是**当前 Collins FFT 数值表示的输出采样窗口发生变化**。连续物理光场本身没有固定 pixel pitch。

程序还提供：

```json
"downstream_sampling_mode": "matched_unfiltered"
```

该模式尝试保持未滤波直接 4F 轨迹的输出 pixel pitch，并使用 scaled Collins。为了避免生成看似漂亮但实际上 aliasing 严重的错误结果，程序会计算采样风险：

\[
R=\frac{N\Delta x_{in}\Delta x_{out}}{\lambda |B|}.
\]

若 `R > 1`，程序直接报错并要求改回 `natural`。对于靠近 Fourier plane 的短传播，保持大 FOV 往往需要 shifted Fresnel / ASM / padding，而不能强行用欠采样的单次 Collins 积分。

---

## 4. 绝对光强、不归一化与图像物理尺寸比例

配置中的输入总功率是绝对标定基准：

```json
"input_total_power_w": 0.001
```

程序将测试图案缩放为满足：

\[
\sum_{x,y} I_0(x,y)\Delta x^2=P_{in}.
\]

因此，所有面输出的 `intensity_raw/*.npy` 和 `intensity_float32_tiff/*.tiff` 均为 **W/m²**，`total_power` 为 **W**；`amplitude_raw` 的单位为 `sqrt(W/m²)`。没有逐面归一化、没有 log、也没有重新缩放以迁就显示。

真正的振幅：

\[
A_z(x,y)=|U_z(x,y)|
\]

直接保存为：

- `intensity_raw/*.npy`：float32 绝对光强，单位 W/m²；
- `intensity_float32_tiff/*.tiff`：同一绝对光强的 float32 TIFF；
- `amplitude_raw/*.npy`：float32 原始振幅，单位 sqrt(W/m²)；
- `amplitude_float32_tiff/*.tiff`：float32 TIFF 原始振幅；
- `complex_field/*.npy`：complex64 复场；
- `phase_raw/*.npy`：float32 相位，单位 rad。

没有逐帧归一化，也没有 log。

PNG 只是显示产品，所有主序列、虚像和圆孔诊断图共用一个**线性 display max**。定量分析请读取 NPY/TIFF。

`overview_intensity_physical.png` 使用全局统一的毫米坐标轴，绘制每个面的实际 FOV；因此各面在图中的宽高比例就是仿真物理比例，而不是把每张 N×N 数组强行画成同样大小。每个单面对应的精确横坐标也保存在 `coordinates/*_x_m.npy`，并写入 `sampling_positions.csv`。

若要与真实相机逐像素标定，仍需把 `input_total_power_w`、输入像素间距和相机像元尺寸/响应替换成实测值；本程序不会虚构相机响应。

---

## 5. ASM 独立对照

```json
"asm_comparison": {
  "enabled": true,
  "padding_factor": 1,
  "propagation_model": "exact"
}
```

输出位于 `asm_comparison/`。其传播链严格为：

\[
ASM(f) \rightarrow t_{L1} \rightarrow ASM(f) \rightarrow t_{L2} \rightarrow ASM(f),
\]

并在存在圆孔时，于配置的 `position_z_m` 处施加同一个二值复场掩膜。`asm_comparison/comparison.json` 给出像面复场的相对 L2 误差、两种方法的总功率和功率比。比较时只消除了不可观测的全局常相位，**没有**对振幅或光强归一化。

`padding_factor` 可设为大于 1 的整数，在 ASM 固定网格外加入零填充保护带；最终保存中心 N×N 观察窗口。启用圆孔时，程序会检查保护带是否至少覆盖 Collins 在圆孔平面的物理 FOV；不足时直接报错，而不会输出一个因窗口截断而失真的“对照”。

`propagation_model="exact"` 使用完整角谱传递函数；`"paraxial"` 使用 Fresnel 传递函数，适用于与近轴 Collins/LCT 做同模型数值核对。两种模型的差异应保留为模型边界，不会被归一化掩盖。

---

## 6. 每个平面的物理尺寸

对于 ABCD：

\[
M=\begin{bmatrix}A&B\\C&D\end{bmatrix},\quad B\ne0,
\]

single-FFT Collins 的自然采样为：

\[
\Delta x_{out}=\frac{\lambda|B|}{N\Delta x_{in}}.
\]

每个输出平面的：

- `dx_m`
- `dx_um`
- `field_width_m`
- `field_width_mm`

都会写入 `sampling_positions.csv`；对应横坐标保存于：

```text
coordinates/*_x_m.npy
```

Fourier plane 满足：

\[
x_F=\lambda f f_x,
\]

因此 Fourier 面物理坐标尺度通常与输入平面不同。

---

## 7. 配置文件

### 原始 4F，不启用新增功能

```bash
python run_4f_collins.py --config configs/default.json --out outputs/default
```

### 同时启用虚像、任意位置圆孔与 ASM 对照

```bash
python run_4f_collins.py --config configs/features_example.json --out outputs/features
```

### 小尺寸功能验证

```bash
python run_4f_collins.py --config configs/features_smoke.json --out outputs/features_smoke
```

---

## 8. 主输出目录

```text
outputs/features/
├─ amplitude_png/
├─ amplitude_raw/
├─ amplitude_float32_tiff/
├─ intensity_raw/                 # W/m²，不归一化
├─ intensity_float32_tiff/        # W/m²，不归一化
├─ phase_png/
├─ phase_raw/
├─ complex_field/
├─ coordinates/
├─ input/
├─ virtual_image/          # 新功能 1
├─ fourier_filter/         # 可移动圆孔的滤波前/后复场
├─ asm_comparison/         # ASM-lens-ASM-lens-ASM 对照
├─ sampling_positions.csv
├─ summary.json
├─ overview_amplitude.png
├─ overview_amplitude_physical.png
├─ overview_intensity_physical.png # 各面真实 FOV 比例
└─ overview_phase.png
```

`sampling_positions.csv` 新增：

- `filter_applied`
- `propagation_branch`

用于明确该平面是直接 Collins 结果，还是从过滤后的 Fourier plane 重新传播得到。

---

## 9. 物理模型边界

这是：

- 理想薄透镜；
- 标量；
- 近轴；
- Collins/LCT 一阶光学模型。

圆孔是理想二值振幅孔径。真实厚透镜、像差、高 NA、强非近轴传播需要更严格的 ASM / Rayleigh–Sommerfeld / 矢量波模型。
