# Collins 4F 复振幅沿程采样器（物理坐标版）

该项目模拟理想薄透镜 4F 系统，并在 `z=0...200 mm` 之间以 `10 mm` 间隔输出 21 个复振幅平面。

默认系统：

- 输入：1000×1000 固定测试图，测试图定义为**强度**；复场振幅为其平方根。
- 输入相位：**平面相位，严格为 0**。
- 波长：532 nm。
- 输入像素间距：2 μm。
- 两个理想薄透镜：`f = 50 mm`。
- Lens 1：50 mm；Fourier plane：100 mm；Lens 2：150 mm；image plane：200 mm。
- 传播：ABCD + Collins/LCT，使用 single-FFT Collins 的**自然物理输出采样**。

## 这版和旧版的主要区别

### 1. 不再使用随机相位

输入复场为

\[
U_0(x,y)=\sqrt{I_0(x,y)}.
\]

所以靠近输入面时应仍能看到输入图像的大致轮廓；靠近 200 mm 像面时应逐渐恢复 180° 坐标反演后的图像。

### 2. 定量振幅绝不归一化

真正的振幅

\[
A_z(x,y)=|U_z(x,y)|
\]

直接保存为：

- `amplitude_raw/*.npy`：float32 原始振幅；
- `amplitude_float32_tiff/*.tiff`：float32 TIFF，仍然是原始振幅；
- `complex_field/*.npy`：complex64 复场；
- `phase_raw/*.npy`：float32 相位，单位 rad。

这些文件没有逐帧归一化、没有 log。

PNG 只能保存整数显示值，因此 `amplitude_png/*.png` 只作为预览，21 帧共用**同一个线性显示范围**；没有 log，也没有逐帧归一化。定量分析请使用 NPY/TIFF。

### 3. 每个平面有自己的物理采样尺寸

对于 ABCD 矩阵

\[
M=\begin{bmatrix}A&B\\C&D\end{bmatrix},\quad B\neq0,
\]

single-FFT Collins 的自然输出像素间距为

\[
\Delta x_{out}=\frac{\lambda|B|}{N\Delta x_{in}}.
\]

因此每个输出平面都保存自己的 `dx_m`、`dx_um` 和计算网格宽度。对应坐标还单独保存在：

`coordinates/*_x_m.npy`

注意：这里的 `N*dx_out` 是**本次数值表示的物理坐标窗口**，不是“光束天然直径”。连续光场本身没有像素尺寸；这是 Collins FFT 形式最自然的采样坐标。

默认 1000×1000、2 μm、532 nm、50 mm 时：

| z | dx | N×dx |
|---:|---:|---:|
| 0 mm | 2.00 μm | 2.00 mm |
| 10 mm | 2.66 μm | 2.66 mm |
| 20 mm | 5.32 μm | 5.32 mm |
| 30 mm | 7.98 μm | 7.98 mm |
| 40 mm | 10.64 μm | 10.64 mm |
| 50–150 mm | 13.30 μm | 13.30 mm |
| 160 mm | 10.64 μm | 10.64 mm |
| 180 mm | 5.32 μm | 5.32 mm |
| 190 mm | 2.66 μm | 2.66 mm |
| 200 mm | 2.00 μm | 2.00 mm |

100 mm Fourier plane 的坐标关系就是

\[
x_F=\lambda f f_x,
\]

因此它的物理坐标尺度与输入平面不同。

## 输出目录

```text
outputs/default/
├─ amplitude_png/              # 16-bit PNG，共享线性显示范围，仅预览
├─ amplitude_raw/              # float32 NPY，真实 |U|
├─ amplitude_float32_tiff/     # float32 TIFF，真实 |U|
├─ phase_png/                  # 16-bit phase preview, [-pi,pi)
├─ phase_raw/                  # float32 phase(rad)
├─ complex_field/              # complex64 U
├─ coordinates/                # 每个平面的 x 坐标，单位 m
├─ input/
├─ sampling_positions.csv
├─ summary.json
├─ overview_amplitude.png
├─ overview_amplitude_physical.png
└─ overview_phase.png
```

`sampling_positions.csv` 给出每个位置的：ABCD、z、像素间距、物理坐标窗口、原始振幅最大值、传播时间、总功率以及相对输入功率。

`overview_amplitude_physical.png` 对所有子图采用相同的毫米坐标画布，可以直接看到不同输出采样窗口的尺度变化。

## 运行

```bash
pip install -r requirements.txt
python run_4f_collins.py --config configs/default.json --out outputs/default
```

程序自动优先 CUDA。

## 关于相位

程序包含已知自由空间载波相位 `exp(i k z)`。理想薄透镜模型没有指定真实玻璃中心厚度，因此真实透镜材料产生的空间常数相位不在模型中。相对相位和二次相位结构由 Collins/LCT 保留。

## 物理模型边界

这是理想薄透镜、标量、近轴的一阶光学模型。Collins/LCT 对该模型是系统级传播表达，但不等同于非近轴 Rayleigh–Sommerfeld / exact ASM 的 Helmholtz 解。若研究高 NA、强非近轴或真实厚透镜，需要换更严格的波动/光学模型。
