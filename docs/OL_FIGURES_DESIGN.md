# OL 图 2–4：实验功能与模型约定

用户确认：图 3 比较不同目镜的放大率和像差；图 4 的行是 RGBD 场景的不同对焦距离，列是不同衍射传播方法下优化得到的全息图。图 1 不在实现范围内。

## 功能与可验证输出

| 图 | 实验 | 原始结果 |
|---|---|---|
| 2 | 两个目标 × Fresnel FFT、完整 ASM、Collins 三种传播求解器；相同 SGD 设置 | 全息相位、统一 ASM 评估的重建、PSNR/SSIM、实际优化时间曲线 |
| 3 | 三种焦距 × 无像差/彗差/球差；同一全息图换目镜，并在各自虚像距离观察 | 复场、光强、OPD、理论放大率、视场和边界诊断 |
| 4 | 同一 RGBD 场景优化 RGB 三张相位全息图；不同虚像对焦距离 × 三种传播求解器 | RGB 相位、逐颜色/距离复场、RGB 重建、分层目标、深度分配和指标 |

图 2、4 三列比较的是传播模型，不标成 HoloNet 等未复现的算法。所有方法的最终质量用同一完整 ASM 光路评估，并另存各自模型的预测。不能保证 Collins 必然获胜。

## 数值和物理约定

- 保留原有 CLI；新增 `run_ol_figures.py`，复用 `src/asm.py`、`src/collins.py` 的传播算子。
- 采用各方法共用的固定像素间距、计算窗口、SLM 零填充、透镜位置、孔径及输出裁剪；观察面不作为物理截光面。
- Collins 使用现有可微 Chirp-Z 积分，运行前检查每段采样风险；完整 ASM 与 Fresnel FFT 为不同传播模型。固定窗口与采样检查不能代替收敛验证。
- 目镜采用薄透镜加圆形有效口径；可叠加归一化 Zernike OPD（defocus、astigmatism、coma、spherical），或加载同尺寸实测 OPD NPY。系数单位为米，phase=2*pi*OPD/lambda。不是厚透镜光线追迹。
- 目镜位置 z_e、实像参考位置 z_r，a=z_e-z_r，要求 0<a<f；虚像距离 b=f*a/(f-a)，放大率 m=b/a。从瞳孔外推距离为 -(eye_relief+b)。
- RGBD 深度定义为从目镜向虚像侧量取的正距离（米）；真实距离图不能直接当逆深度/相对灰度图使用。RGB 文件按配置解释为 sRGB 或线性强度，深度 NPY 与 RGB 像素对齐，不独立缩放。
- 以配置的深度层中心做最近层分配。三个颜色独立优化，不声称一张共享相位可同时产生任意 RGB 场景。不同深度切片非相干相加不会被当成真实对焦图：每个对焦结果都来自复场传播。
- 图 3 固定全息图展示换镜的实际影响，本版不对每个目镜重新优化，以免优化补偿掩盖像差。所有面板使用相同物理 FOV 与固定曝光。
- 图 2/4 SGD 用同样初相、学习率和迭代数；GPU 计时在边界同步，评估/文件保存计时单列，不混进优化时间。曲线报告实际测量，不填参考图数据。
- 指标使用固定强度标尺，不逐图峰值归一化；SSIM 按原论文 Gaussian 局部统计公式，RGB 按通道均值。PNG 仅显示，NPY 是定量数据。
- 内置图案/RGBD 是可重复的合成演示，输出明确标注，不能直接当作论文实验数据。实拍不在用户确认后的图 3 范围内。

## 模块边界

`src/paper_optics.py`：三种传播方法和目镜/瞳孔光路。
`src/paper_scene.py`：灰度/RGB/RGBD 载入、演示场景和深度分层。
`src/paper_metrics.py`：固定标尺 PSNR/SSIM。
`src/paper_optimization.py`：共享 SGD、统一评估、同步计时。
`src/paper_experiments.py`：三个图的批量实验编排和原始结果导出。
`src/paper_plotting.py`：从实验结果绘制 PNG/PDF/SVG。
`src/paper_io.py`：数值结果与运行环境记录；`src/paper_validation.py`：复用已保存的相位检查 padding 敏感性。
配置集中在 `configs/ol_figures_*.json`；使用说明与文件职责放 `docs/OL_FIGURES.md`。

## 验证

先验证零像差透镜、OPD 波长缩放、目镜几何、传播梯度、固定曝光指标、RGBD 分层守恒，再测三种方法的小尺寸 SGD 与整条 CLI。运行并目视检查三个图。报告采样/窗口诊断；不宣称硬件或全尺寸收敛。

实现中确认的采样约定：SLM 像素和观察像素分别设置。Collins 按每段实际被下一个物理孔径/观察窗口消费的支持检查，保护带不能误当作照明口径；最终验证仍需要加大窗口复算。额外检查每个目镜有效口径内的未包裹透镜/OPD 相位。屈光度以瞳孔到虚像距离 `eye_relief+b` 计算。

参考：Zernike 正交归一形式见 https://opg.optica.org/ao/abstract.cfm?uri=ao-52-10-2062 ；SSIM 原始论文见 https://www.cns.nyu.edu/pub/lcv/wang03-reprint.pdf 。
