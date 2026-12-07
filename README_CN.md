# Collins 4F 复振幅沿程采样器（任意位置圆孔 + ASM 对照版）

首次克隆请初始化 Git 子模块。Linux 服务器的克隆、环境安装和最小运行命令见[服务器迁移说明](docs/SERVER_SETUP_CN.md)。

## 单透镜程序：在 PyCharm 直接运行

打开 `run_single_lens_collins.py`，右键 **Run** 即可。不需要命令行参数，未填写图片时自动使用内置示例。
该入口仅依赖 `numpy`、`Pillow` 和 `matplotlib`，安装命令：`python -m pip install numpy Pillow matplotlib`。

在程序顶部修改：

```python
INPUT_IMAGE = r"D:\实验图片\test.png"  # 输入强度图片；留空使用内置示例
PHASE_MODE = "uniform"                # "uniform" 均匀相位，或 "random" 随机相位
UNIFORM_PHASE_RAD = 0.0                # 均匀相位值，单位 rad
RANDOM_SEED = 42                       # 随机相位种子
WAVELENGTH_M = 532e-9                  # 波长，单位 m
PIXEL_PITCH_M = 8e-6                   # 输入像素间距，单位 m
Z1_M = 0.05                           # 输入面到透镜的距离，单位 m
Z2_M = 0.05                           # 透镜到输出面的距离，单位 m
FOCAL_LENGTH_M = 0.10                  # 焦距，单位 m
```

图片按相对强度读取并除以最大值，复振幅为 `sqrt(I) * exp(i*phase)`；彩色图转为灰度，原始宽高保持不变，16 位灰度保留层次。
程序按 `M = P(z2) @ L(f) @ P(z1)` 计算总 Collins 积分，等价于理想无限口径薄透镜的“传播 → 透镜 → 传播”。
成像条件 `B=0` 使用成像极限，支持倒像和放大率；两段距离允许为零，焦距可为负数但不能为零。

默认结果保存在 `outputs/single_lens/`（相对于程序目录，与 PyCharm 工作目录无关）：

- `output_intensity.png`：16 位灰度强度图，按输出峰值线性归一化以便显示。
- `output_phase.png`：16 位灰度相位图，灰度 0～65535 对应 −π～π rad。
- `overview.png`：输入/输出强度和相位对照图，坐标标为实际毫米。
- `result.npz`：原始输入/输出复场、强度、相位与输出坐标 `x_m`、`y_m`。
- `parameters.json`：实际参数、ABCD 矩阵、输入/输出功率、输出像素间距及采样提示。

`SHOW_FIGURE = False` 可关闭弹窗。每次运行覆盖该输出目录中的同名结果；需要保留时修改 `OUTPUT_DIR`。

注意：模型为单色、标量、近轴、理想无限口径薄透镜。FFT 自然采样下输出像素间距随参数改变，矩形图的输出 x/y 间距也可能不同，不能直接按 PNG 的像素尺寸比较物理大小。
例如 `z1=z2=f` 得到傅里叶面，强度可能集中在很小的中心区域；`z1=z2=2f` 得到等倍率倒像。
接近但未达到成像条件时可能发生二次相位欠采样，程序会提示；需以相同物理视场、更高采样分辨率比较结果。功率守恒不代表采样已经收敛。

读取原始结果：

```python
import numpy as np
data = np.load("outputs/single_lens/result.npz")
field = data["output_complex_field"]
intensity = data["output_intensity"]
phase = data["output_phase"]  # 弧度
```

## OL 图 2、3、4 的实验功能

新增 `run_ol_figures.py`：三种传播方法的重建/耗时/质量比较、不同目镜放大率与像差扫描、RGBD 多深度全息图优化与重对焦。原有入口保留。运行 `python run_ol_figures.py --config configs/ol_figures_demo.json --out outputs/ol_demo`，具体输入约定、参数、模块职责与验证方法见 [docs/OL_FIGURES.md](docs/OL_FIGURES.md)。内置数据仅用于合成演示。

## 当前默认：固定网格逐元件传播（2026-09 修正）

`python run_4f_collins.py --config configs/default.json --out outputs/sequential`

入口现在默认使用 `propagation_engine="sequential"`：传播 F → 第一透镜相位 → 传播 2F → 第二透镜相位 → 传播 F。每个观察面从最近的物理元件后复场计算，观察面数量不会改变传播结果。所有面使用同一个像素间距和同一个零填充计算窗口，并保留整个窗口继续传播；默认计算边长为输入的 8 倍。保存窗口默认边长为输入的 3 倍（可设 `output_n`），裁剪仅发生在保存时。圆孔在配置的 z 处乘到完整复场上。

`propagation_model="paraxial"` 使用 Fresnel 频域传递函数（与 Collins 的近轴自由传播模型相同，但不是单 FFT 自然网格算法）；`"exact"` 使用完整 ASM。旧实现只在 `propagation_engine="legacy_collins"` 时运行。下方关于自然网格和百分位显示的历史说明仅适用于旧实现。

预览采用逐面 asinh 动态范围压缩，0 对应黑色，峰值对应白色，保留亮部结构；PNG 不用于跨面亮度比较。NPY/TIFF 仍是未经显示归一化的数值。所有新图共享计算 FOV，不能将输入图案尺寸误当成整个填充窗口。

此前单 FFT 的输出间距 `lambda*z/(N*dx)` 随 z 增大。将这些不同窗口的数组直接画成等大图片会造成视觉缩小。取消尺寸标注或单独调整曝光都没有解决这一问题。此前“固定窗口功率下降就是传播错误”的判断也不成立：观察窗口内的功率可以因扩散而下降，只有完整计算窗口及其边界误差才有意义。

新输出 `sampling_positions.csv` 记录完整网格功率、像素间距及外侧 5% 边带功率占比。边界诊断不是收敛证明；较大衍射角或边界能量明显时需增加 padding 并比较结果。硬边测试图的局部亮纹不必单调变大，零相位高斯光束则用解析束宽严格验证。运行 `python verify_diffraction.py` 可重现第一段高斯扩散检查。

若开启 `asm_comparison`，输出相同网格上逐面的 Fresnel/完整 ASM 强度误差。虚像分支同样保持计算网格，旧 `output_pixel_pitch_m` 参数不用于重采样。

---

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

## 4. 绝对光强与显示归一化

配置中的输入总功率是绝对标定基准：

```json
"input_total_power_w": 0.001
```

程序将测试图案缩放为满足：

\[
\sum_{x,y} I_0(x,y)\Delta x^2=P_{in}.
\]

因此，所有面输出的 `intensity_raw/*.npy` 和 `intensity_float32_tiff/*.tiff` 均为 **W/m²**，`total_power` 为 **W**；`amplitude_raw` 的单位为 `sqrt(W/m²)`。这些定量文件没有逐面归一化，也没有 log。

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

PNG 只是显示产品。为避免某一面极亮而使其他面死黑或死白，程序对**每一张 PNG 单独**做线性百分位曝光；默认使用第 99.5 百分位，可通过下列配置调整：

```json
"display_percentile": 99.5
```

这不会修改 NPY/TIFF 的绝对数值。定量分析请读取 NPY/TIFF。

不再输出按 FOV 强行缩放的“物理尺寸拼图”，避免把数值传播网格误读为衍射斑的实际大小。`overview_amplitude.png`、`overview_intensity.png` 只显示各面的场分布演化；数值坐标仍可在 `coordinates/*_x_m.npy` 与 `sampling_positions.csv` 中查询。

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

## 6. 每个平面的采样信息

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
├─ intensity_png/                 # 每面独立曝光，仅显示用途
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
├─ overview_intensity.png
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

---

## 10. SGD 相位型全息图优化

新增入口只优化 LCOS-SLM 的相位，不改变现有沿程采样命令：

```powershell
python optimize_hologram_sgd.py --config configs/optimize_real_asm.json --out outputs/optimization_real
python optimize_hologram_sgd.py --config configs/optimize_virtual_custom.json --out outputs/optimization_virtual
```

两种模式共用同一个 `torch.optim.SGD` 优化循环、目标强度定义和输出格式。

### 10.1 全息图到实像：`real_asm`

传播链为：

```text
phase-only SLM → ASM(z_real) → real-image intensity → loss
```

关键配置：

```json
"optimization": {
  "mode": "real_asm",
  "iterations": 300,
  "learning_rate": 5.0,
  "momentum": 0.9
},
"real_image": {
  "distance_m": 0.04,
  "propagation_model": "paraxial"
}
```

`propagation_model` 可选 `paraxial` 或 `exact`。传播使用固定像素间距 ASM，并在零填充计算窗口中保留完整复场；只有中心目标窗口参与损失。

### 10.2 全息图到虚像：`virtual_custom`

传播链为：

```text
phase-only SLM
→ Collins 到目镜
→ 目镜薄透镜相位
→ Collins 到固定瞳孔
→ 偏心圆形瞳孔滤波
→ 无透镜负距离 Collins 外推
→ apparent virtual-image intensity
→ loss
```

设实像参考面为 `z_r`、目镜为 `z_e`、目镜焦距为 `f_e`，则：

```text
a = z_e - z_r
0 < a < f_e
b = f_e * a / (f_e - a)
m = b / a
```

其中 `b` 是目镜到表观虚像的距离，`m` 是几何放大率。瞳孔距目镜为 `eye_relief`，因此最后一段必须使用：

```text
propagation_distance = -(eye_relief + b)
```

最后一段不再乘目镜相位，因为它是人眼对出射波前的表观虚像反向外推；目镜相位仍保留在前向计算图中，所以 SGD 梯度返回 SLM 时不会漏掉目镜。

当前版本只优化一个固定瞳孔：

```json
"pupil": {
  "eye_relief_m": 0.02,
  "diameter_m": 0.004,
  "center_x_m": 0.0,
  "center_y_m": 0.0,
  "pixel_pitch_m": 3.5e-05
}
```

所有 Collins 平面都显式配置物理 pixel pitch，并在运行前检查采样风险。瞳孔必须与瞳孔面计算窗口相交，否则程序直接报错。

### 10.3 目标、照明和输出

`target.image_path` 可指向普通灰度图；省略时使用仓库内置测试图。图像仅在载入时缩放为 `n×n` 并归一化一次，优化过程中不会逐帧峰值归一化。`optimization.target_gain` 是固定的目标强度增益；虚像链路因瞳孔截光使用较小默认值，这不是每轮自适应归一化。`illumination.amplitude_path` 可指向与 SLM 尺寸一致的非负 `.npy` 振幅；省略时使用均匀照明。

每次优化输出：

```text
config_used.json
summary.json
loss_history.csv
hologram/phase_raw.npy
hologram/phase.png
target/intensity_raw.npy
target/intensity.png
reconstruction/complex_field.npy
reconstruction/intensity_raw.npy
reconstruction/intensity_float32.tiff
reconstruction/intensity.png
checkpoints/iteration_XXXX.npz
```

NPY/TIFF 是未经显示归一化的定量结果；PNG 只用于预览。当前实现是单色、标量、相干数值模型，CPU smoke 测试不代表全分辨率 GPU 收敛、真实 LCOS 标定、人眼视网膜成像、RGB 或实验一致性。
