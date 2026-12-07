# CDI–ASM 传播精度与 VIA 全息优化验证

正式结果见 [outputs/RESULTS.md](outputs/RESULTS.md)，任务书原文见 [TASK.md](TASK.md)。正式运行采用 72 mm 带限 ASM 窗口，另以 96 mm 复算。首轮 18 mm 完整运行归档于 [outputs_window18mm/](outputs_window18mm/)，供核查窗口对比较的影响。

## 仓库审计与复用

| 仓库路径 | 本实验用途 |
| --- | --- |
| `src/abcd.py` | 直接调用传播和薄透镜矩阵，使用 `P(z2) @ L(f) @ P(z1)`。 |
| `src/collins.py` | 沿用 Collins 核符号与 Bluestein 补齐规则。新增矩形异尺寸、任意物理中心和可缓存的轴向 CZT。 |
| `src/asm.py` | 核对 paraxial FFT 传递函数、薄透镜相位与归一化。现有方阵 API 在此尺寸和多视图下不适用，本实验实现同一近轴传递函数的可分离矩形版本，补充截频与物理窗口控制。 |
| `src/paper_optics.py`、`src/optimization_propagation.py` | 核对目镜、圆瞳和已有虚像定义。原有 apparent-virtual-plane 路径采用瞳后反传，本实验新增可变调焦的薄透镜相机与真实传感器成像。 |
| `src/paper_metrics.py` | 直接调用固定 `data_range` 的 PSNR 和高斯加权 SSIM。 |
| `src/paper_scene.py`、`reference_sources/neural-3d-holography/data/test` | 已核对 RGB-D 加载器与本地样例。用可审计、具公开复现实验定义的三层自生成图案，避免依赖权属未逐图核准的样例。 |
| `src/paper_optimization.py`、`src/paper_plotting.py` | 核对旧优化和绘图约定。新实验需要 Adam、完整逐步日志、可恢复快照、固定感兴趣区域与独立评价，均在本目录实现。 |

## 复现

正式运行环境为 Windows、Python 3.12.4、PyTorch 2.11.0+cu128、8 GB NVIDIA RTX 4060 Laptop GPU。依赖 PyTorch、NumPy、SciPy、PyYAML、Matplotlib 和 Pillow。版本见输出目录的 `environment.json`。在仓库根目录用 PowerShell 执行。

```powershell
python -B -u experiments/cdi_asm_accuracy/run.py --stage all --device cuda --output experiments/cdi_asm_accuracy/reproduction
```

也可按顺序执行 `check`、`propagation`、`optimization`、`evaluate`、`diagnostics`、`plot`。各阶段需指向同一 `--output`。默认输出为 `outputs`。中断后加 `--resume`，程序核对配置、目标和初相位哈希，从最近一次持久化的 Adam 步恢复。每 25 步保存一次。已完成的全息图会跳过重复训练。可替换 `--device cpu` 或使用自己的 `--config` 和独立输出目录。

```powershell
python -B experiments/cdi_asm_accuracy/tests/verify_delivery.py
python -B experiments/cdi_asm_accuracy/tests/verify_resume.py
```

## 相位、传播和瞳后观察

- 物理 SLM 为 135×240，像素间距 6.4 µm，口径 0.864×1.536 mm。每个像素等幅相位调制，实验 A 在其上乘固定非均匀振幅。每个物理像素复数值被零阶保持到各子采样格，行列中心始终由各自单元边界确定。
- 统一波长 520 nm，理想目镜焦距 100 mm。自由空间 FFT 传递函数为 `exp(-i*pi*lambda*z*(fx²+fy²))`，薄透镜为 `exp(-i*pi*r²/(lambda*f))`。离散 FFT 按 PyTorch 默认归一化。Collins 保留 `1/(i*lambda*B)` 和像素积分权重。各算子均省去纵向常相位，复场评分只配准一个空间常相位。B=0 采用成像极限的坐标缩放、振幅因子与二次相位。
- ASM-BL 在固定 SLM 矩形外补零，保留同一传播窗口跨过两段自由空间和目镜，再以八点物理坐标插值取出指定 ROI 或瞳孔附近采样。每轴的近轴带限为 `abs(f) <= L/(2*lambda*abs(z))`，同时受 FFT Nyquist 限制。尺寸按 FFT 高效长度向上取整。ASM-basic 使用无补零周期窗并取消附加带限。由于光路在施加圆瞳前可分离，实际逐轴 FFT 预计算物理像素的响应，避免在显存中分配完整二维补零数组。几何、边界、轴方向和各段坐标见 `geometry.json`，实际 FFT 尺寸见 A 的 CSV 和 B 的日志元数据。
- CDI-CZT 将目镜等效进线性正则变换，输出直接落在相同物理坐标。CZT 内部 FFT 补齐用于 Bluestein 卷积。圆形瞳孔在真实轴向位置作用于场，后续通过同一物理观察模型。圆孔边界使用圆与采样单元的相交面积作为权重。
- VIA 的 SLM 至目镜距离为 80 mm，标称目镜至瞳孔距离为 100 mm，圆瞳直径 5 mm。三层虚像分别距目镜 0.30、0.45、0.70 m，目标为 512×288 pixels，标称横向张角 14 mrad。相机光轴平行于目镜轴，在各瞳孔中心放置薄透镜并沿用固定 17 mm 传感器距离。对距离瞳孔 `o` 的目标层，调焦为 `1/f_eye=1/0.017+1/o`。每个观察条件的传感器坐标由同一个目标平面的物理点投影得到。场景共 12 个条件且等权。
- 参考 R 在 SLM 真实像素上独立用 4、8、12 阶的 Gauss–Legendre 求积构造直接矩阵。实验 A 另做物理像素 sinc 解析傅里叶对照，以及每个平面 25 点的直接 Fresnel 子像素求和。实验 B 的参考相机用直接 Fourier 求积，瞳孔每轴 384→576→768；训练相机为固定 384 的 CZT。B 的每张全息图统一由最终 R 重建，并保存前一级参考场以量化收敛。A 使用双精度。B 直接相位核及像素求积用双精度构造，保存并使用单精度复场。
- A 的强度量程是固定入射振幅全同相时的理论上界。B 使用固定 30 的物理强度标度和目标峰值 1。两阶段均无逐图曝光拟合。PSNR 在固定 512×288 网格的强度上计算。SSIM 是固定量程的 11×11 高斯窗口指标。报告中的均值是 12 个视图指标的算术平均，各视图属于一个场景的一次训练。
- 1× 时分离的 ASM 和 Collins 可受不同的混叠情形影响。偏心瞳孔可到达 ±5.5 mm，超过某些方向的 1× midpoint 场可无混叠表示的范围。圆瞳通光和目标探针另经 R 验证。结果适用于本配置下的单色、单场景、单种子仿真。

## 结果数据

- `propagation_metrics.csv` 为 24 份单向传播评价，原始复场、共同坐标、解析场和 R 均以 NPY 保存。
- `optimization_metrics.csv` 为 8 次优化的独立复评摘要，`evaluation_per_view.csv` 为 96 个视图。每次训练保存物理相位、0→500 步损失、Adam checkpoint 和输入指纹。
- `reference_reconstructions/` 保存所有独立复评视图的原始传感器复场、强度和相邻精度参考复场。索引顺序为 `[P0/Px/Py/Pz, Near/Mid/Far, y, x]`。
- `reference_convergence.csv`、`asm_window_check.csv`、`asm_window_sensitivity.csv`、`asm_high_refinement_window.csv`、`pupil_coverage.csv` 与 `gradient_diagnostic.csv` 提供收敛、窗口、通光和初相位梯度证据。
- Fig. A 为 24 个传播结果，Fig. B 为每张相位的 12 视图平均 PSNR。Fig. C 固定 Mid/P0 与 0–1 线性强度显示范围。PNG 为 600 dpi，PDF 为矢量曲线和嵌入字体。这里没有多次重复的误差条。
