# 图 2、3、4 的实验代码使用说明

本次只增加这三个图需要的数值实验功能。原来的 `run_4f_collins.py`、`optimize_hologram_sgd.py` 和已有模型保持兼容。新入口为 `run_ol_figures.py`，只使用现有依赖。

## 直接运行

在项目根目录执行以下单行命令。输出目录必须为空或尚不存在，避免新旧实验混在一起。

```powershell
python run_ol_figures.py --config configs/ol_figures_demo.json --out outputs/ol_demo
```

默认使用 GPU（不可用则 CPU）。内置两张灰度目标和一组 RGBD 图案，无需另找数据即可运行。演示不是投稿数据，图中会显示 synthetic demonstration。

小尺寸检查（CPU，32×32，4 次迭代，只验证流程）：

```powershell
python run_ol_figures.py --config configs/ol_figures_smoke.json --out outputs/ol_smoke
```

只运行某些图：

```powershell
python run_ol_figures.py --config configs/ol_figures_demo.json --out outputs/ol_rgbd --figures 4
```

只从已保存的数据重新绘图，不优化、不改相位：

```powershell
python run_ol_figures.py --out outputs/ol_demo --plot-only
```

固定已保存的相位，在更大的 ASM 计算窗口重算：

```powershell
python run_ol_figures.py --out outputs/ol_demo --check-padding 32
```

该命令产生 `padding_check_32.json`，比较中心物理观察窗口的复场与强度相对 L2 差异。它只检查参考 ASM 的窗口敏感性，不重新优化，也不证明所有求解器或像素间距已收敛。实测 OPD 图不能凭空扩大，相关换镜条件会明确标为跳过。

## 三张图分别实现什么

### 图 2：重建与速度—质量对比

默认两行对应两张目标，三列分别为 Fresnel FFT、完整 ASM、Collins。三者均用 SGD，目标、初相、目镜、瞳孔、采样、迭代数、学习率相同。比较的是传播求解器，没有借用 HoloNet 等方法名称或已有论文的曲线。

每个方法保存自己的预测，以及用同一完整 ASM 光路计算的重建。图版和 PSNR/SSIM 使用后者；原始预测可单独检查。耗时是同步后的实际 forward/backward/SGD 时间；评估、写盘不算进优化曲线，评估时间另存。曲线按同一迭代点对各目标的时间和 PSNR 求均值，没有插值构造优劣。

### 图 3：目镜放大率与像差

默认三行焦距为 50/60/80 mm，三列为无像差、80 nm RMS x 彗差、80 nm RMS 球差。先在参考目镜下优化一次，然后**固定这张全息图换目镜**，在各目镜自己的表观虚像面观察，不重新优化来掩盖换镜影响。

设 SLM 位于 0、实像参考面为 z_r、目镜为 z_e：

```text
a = z_e - z_r
0 < a < f
b = f*a/(f-a)
m = b/a
从瞳孔外推到虚像：distance = -(eye_relief+b)
```

所有格子使用同一物理视场、同一曝光。保存的是理论几何放大率，不把散斑图上的局部纹理大小当作实测放大率。

`aberrations[].coefficients_m` 支持以下**单位 RMS 归一化 Zernike OPD**，系数单位为米：

| 配置名 | 表达式（x、y 用有效半径归一化，r²=x²+y²） |
|---|---|
| defocus | sqrt(3)·(2r²−1) |
| astigmatism_x | sqrt(6)·(x²−y²) |
| astigmatism_45 | sqrt(6)·2xy |
| coma_x / coma_y | sqrt(8)·(3r²−2)·x / y |
| spherical | sqrt(5)·(6r⁴−6r²+1) |

目镜复透过率为：薄透镜相位 × exp(i·2π·OPD/λ) × 有效口径。`opd_path` 可加载与完整计算网格同尺寸的实测 OPD `.npy`，与配置的像差相加。其方向与本程序中心坐标一致，单位必须为米。

这是薄透镜加指定波前误差，不是读取镜片曲率、玻璃材料的厚透镜设计软件。RGB 默认认为焦距不随波长变化；OPD 相位随波长变化。

### 图 4：RGBD 多深度优化与重对焦

每列对应一个传播求解器，每行对应 `figure4.depths_m` 中的一个虚像距离 b。图中屈光度以瞳孔为参考，D=1/(eye_relief+b)，不把 1/b 当作观察者的调焦需求。为每种方法优化 **R、G、B 三张独立相位图**，这三张图共同服务所有深度层；不是每行换一组全息图。

RGBD 按最近的配置深度中心分层。目标体积的形状为 `[depth,color,H,W]`；每层只保留属于该层的彩色目标，其余位置为零。优化使用各层完整振幅 MSE 加配置权重的平均强度误差，所以会包含多平面相互约束，不能保证任意 RGBD 场景完全重建。对焦图由同一个瞳孔复场在不同距离传播得到，不是把预先模糊的图片拼出来。

三张相位适合分色显示的数值模型；本版本不将三色相位合成一张同时显示的共享相位，也不模拟视网膜和真实 LCOS 标定。

## 换成自己的数据

复制 demo JSON 后修改配置，路径相对于运行命令时的工作目录，也可使用绝对路径。JSON 中 Windows 反斜杠必须写成 `\\`，或直接用 `/`。

图 2/3 的灰度目标：

```json
{"image_path": "data/target.png"}
```

替换 `figure2.targets` 的各项、`figure3.target`。读入时灰度化并缩放为 n×n，除以 255；不按每张图片的最大值再调亮。

图 4 的 RGBD 输入：

```json
"scene": {
  "rgb_path": "data/scene_rgb.png",
  "depth_path": "data/scene_virtual_distance.npy",
  "color_space": "srgb",
  "depth_scale_to_m": 1.0
}
```

- RGB 与深度必须先完成配准且原始宽高相同。程序共同缩放：RGB 双线性、深度最近邻。
- RGB 图片解释为 sRGB，先转线性强度。已有线性强度的图片可配置 `linear`。
- 深度 NPY 必须为二维、有限、正数；其含义是**从目镜向虚像侧量取的正距离**，不是相机原始 z、归一化灰度或逆深度。毫米输入设 `depth_scale_to_m: 0.001`。
- 黑色背景也需要一个合法距离值。代码不猜测缺失深度。
- 默认层中心为 0.12、0.20、0.30 m；`scene.json` 保存最大深度量化误差。

## 物理采样与可调参数

| 参数 | 含义 |
|---|---|
| n | SLM 和导出观察图的像素边长 |
| pixel_pitch_m | SLM 与内部传播网格像素间距 |
| output_pixel_pitch_m | 虚像观察像素间距；可与 SLM 不同 |
| padding_factor | 完整计算边长为 n×padding_factor |
| wavelengths_m | R/G/B 波长，单位米 |
| optics | 实像参考面、目镜位置/焦距/口径、瞳孔与眼距 |
| optimization | SGD 迭代、学习率、动量、种子、记录间隔、固定目标强度增益 |
| plot | 可调整的图宽和 DPI；默认宽度不是期刊合规认证 |

观察采样使用同一套物理坐标，插值实部与虚部（与网格重合的整数倍观察间距直接对应原始采样点）。观察窗口不能超出计算窗口。观察只影响损失/导出，不截断继续传播的光场。

Collins 检查每段实际使用的输入/输出物理支持。SLM→目镜受目镜有效口径限制，目镜→瞳孔受瞳孔限制；超出下一片物理孔径的计算保护带值不会继续传播。不能把未使用的保护带尺寸当作照明口径；这也不意味着通过检查就没有混叠。另检查有效口径内的未包裹透镜/OPD 相位是否欠采样。最终仍需做窗口和采样收敛实验。

demo 用 64×64 SLM、8 μm 像素、40 μm 虚像观察像素、16 倍计算边长。较大的眼距与口径是演示参数，不代表已有实物光路。不要只把 n 改大：还需同步核对物理孔径、像素间距、观察视场与采样条件。

## 结果目录

```text
figure2.png / .pdf / .svg
figure3.png / .pdf / .svg
figure4.png / .pdf / .svg
rgbd_input.png / .pdf / .svg
config_used.json, manifest.json, x_m.npy
figure2/target_XX/METHOD/phase.npy, model_fields.npy, evaluation_fields.npy, history.csv
figure2/metrics.csv
figure3/fixed_phase.npy, cases.json, case_RR_CC/{complex_field.npy,intensity.npy,opd_m.npy,metadata.json}
figure4/input_rgb_linear.npy, input_depth_m.npy, depth_assignment.npy, target_layers.npy, scene.json
figure4/METHOD/phase_rgb.npy, model_fields.npy, evaluation_fields.npy, history.csv
figure4/metrics.csv
padding_check_N.json  # 运行 --check-padding 后产生
```

图 4 的 `phase_rgb.npy` 为 `[3,n,n]`，场/强度堆栈为 `[depth,3,n,n]`。相位单位 rad，范围 `[0,2π)`；强度为相对线性值，不标为 W/m²。RGB 预览只做统一曝光和 sRGB 显示映射。PSNR/SSIM 直接读取原始强度，固定 data_range=target_gain，不按重建结果峰值归一化。完全相同图像的 PSNR 为正无穷，JSON 以 null 配合 `psnr_is_infinite` 表示。

`diagnostics.json` 保存边界能量和孔径覆盖。低边界能量只是诊断；较大的 `padding_check` 差异说明当前结果不可用于模型优劣结论。`manifest.json` 记录设备、版本、Git 提交和源码 SHA256。

## 文件职责与检查

| 文件 | 职责 |
|---|---|
| paper_optics.py | 同一光路、三种求解器、目镜 OPD、观察采样 |
| paper_scene.py | 灰度/RGBD 输入与深度分层 |
| paper_metrics.py | 固定标尺 PSNR/SSIM |
| paper_optimization.py | 统一 SGD 与独立计时/评估 |
| paper_experiments.py | 按图号编排实验，不负责画图 |
| paper_io.py | 原始数组、CSV、JSON 与环境记录 |
| paper_plotting.py | 只从保存的数据绘图 |
| paper_validation.py | 复用相位检查窗口敏感性 |

```powershell
python -m pytest -q -p no:cacheprovider --basetemp "$env:TEMP/collins_ol_tests"
python -m ruff check src/paper_*.py tests/test_paper_*.py run_ol_figures.py
python -m ruff format --check src/paper_*.py tests/test_paper_*.py run_ol_figures.py
```

参考公式：[Zernike 原始研究表格](https://opg.optica.org/ao/abstract.cfm?uri=ao-52-10-2062)、[Wang 等的 SSIM 原始论文](https://www.cns.nyu.edu/pub/lcv/wang03-reprint.pdf)。
