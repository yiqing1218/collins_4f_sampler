"""在 PyCharm 中直接运行：强度图片 -> 传播 z1 -> 薄透镜 f -> 传播 z2。

使用总 ABCD 矩阵计算 Collins 积分，适用于标量、单色、近轴、无限口径薄透镜。
只依赖 numpy、Pillow、matplotlib；不需要 GPU，也不需要命令行参数。
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
from PIL import Image


# ====================== 用户参数：一般只需修改这里 ======================
# 图片表示相对强度 I，程序用 U = sqrt(I) * exp(i*phase) 构造复振幅。
# 支持中文路径。空字符串表示使用内置示例；相对路径相对于本程序所在目录。
# 例如：INPUT_IMAGE = r"D:\实验图片\test.png"
INPUT_IMAGE = ""

# "uniform"：均匀相位；"random"：每个像素独立随机相位，范围 [-pi, pi)。
PHASE_MODE = "uniform"
UNIFORM_PHASE_RAD = 0.0       # 均匀相位值，单位：弧度。
RANDOM_SEED = 42             # 固定种子方便重复实验；改种子可更换随机相位。

WAVELENGTH_M = 532e-9        # 波长，单位：米，例如 532 nm。
PIXEL_PITCH_M = 8e-6        # 输入图像一个像素对应的实际长度，单位：米。
Z1_M = 0.05                 # 输入面 -> 透镜的距离，单位：米，允许为 0。
Z2_M = 0.05                 # 透镜 -> 输出面的距离，单位：米，允许为 0。
FOCAL_LENGTH_M = 0.15       # 薄透镜焦距，单位：米；正值会聚、负值发散，不能为 0。

# 保留图片原始宽高，不拉伸、不缩放；图像像素间距由 PIXEL_PITCH_M 指定。
# FFT 使用自然采样：输出像素间距一般与输入不同，实际坐标见 result.npz。
# B != 0 时：dx_out = wavelength * abs(B) / (图片宽度 * dx_in)。
# 成像条件 B=0 时：输出像素间距 = abs(A) * 输入像素间距。
OUTPUT_DIR = "outputs/single_lens"
SHOW_FIGURE = True          # True：运行后弹出输入/输出对比图；False：只保存文件。
DEMO_SHAPE = (512, 512)     # 仅用于内置示例，顺序为（高度，宽度）。
# ======================================================================

BASE_DIR = Path(__file__).resolve().parent


def load_intensity(path: str | Path) -> np.ndarray:
    """读取相对强度，按最大值归一化到 [0,1]；保留 16 位灰度的层次。"""
    with Image.open(path) as image:
        # F 为浮点灰度，避免先转 L 导致 16 位数据截断为 8 位。
        intensity = np.asarray(image.convert("F"), dtype=np.float64)
    if not np.isfinite(intensity).all() or np.any(intensity < 0):
        raise ValueError("输入强度必须为有限、非负数，请检查图片。")
    peak = float(intensity.max())
    return intensity / peak if peak > 0 else intensity


def demo_intensity(shape: tuple[int, int]) -> np.ndarray:
    """生成非对称示例强度图，可辨认透镜成像时的翻转。"""
    height, width = shape
    y, x = np.meshgrid(np.linspace(-1, 1, height), np.linspace(-1, 1, width), indexing="ij")
    image = np.zeros(shape, dtype=np.float64)
    image[(x + 0.32)**2 + (y + 0.20)**2 < 0.22**2] = 1.0
    image[(np.abs(x - 0.30) < 0.15) & (np.abs(y - 0.20) < 0.26)] = 0.6
    image[(np.abs(x + 0.35) < 0.22) & (np.abs(y - 0.42) < 0.04)] = 0.8
    return image


def build_input_field(
    intensity: np.ndarray, phase_mode: str, uniform_phase_rad: float, seed: int
) -> np.ndarray:
    intensity = np.asarray(intensity, dtype=np.float64)
    if intensity.ndim != 2 or min(intensity.shape) < 2:
        raise ValueError("输入强度必须是宽高均不小于 2 的二维数组。")
    if not np.isfinite(intensity).all() or np.any(intensity < 0):
        raise ValueError("输入强度必须为有限、非负数。")
    if phase_mode == "uniform":
        if not np.isfinite(uniform_phase_rad):
            raise ValueError("UNIFORM_PHASE_RAD 必须为有限数。")
        phase = np.full(intensity.shape, uniform_phase_rad)
    elif phase_mode == "random":
        phase = np.random.default_rng(seed).uniform(-np.pi, np.pi, intensity.shape)
    else:
        raise ValueError('PHASE_MODE 只能设置为 "uniform" 或 "random"。')
    return np.sqrt(intensity) * np.exp(1j * phase)


def propagate_single_lens(
    field: np.ndarray,
    *,
    wavelength_m: float,
    pixel_pitch_m: float,
    z1_m: float,
    z2_m: float,
    focal_length_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """计算两段传播和中间薄透镜的总 Collins 变换。

    M = P(z2) @ L(f) @ P(z1) = [[A,B],[C,D]]。
    B != 0 时（省略积分变量的二维写法）：
      U2 = exp(ik(z1+z2)) / (i*lambda*B)
           * exp(i*pi*D*r2²/(lambda*B))
           * integral[U1*exp(i*pi*A*r1²/(lambda*B))
                      * exp(-i*2*pi*(x1*x2+y1*y2)/(lambda*B)) dx1 dy1]。
    采用 FFT 匹配的输出坐标。B=0 使用成像极限，不除以 B。
    理想无限口径透镜下，合成 ABCD 后积分等价于逐段传播，避免中间面裁剪。
    """
    values = [wavelength_m, pixel_pitch_m, z1_m, z2_m, focal_length_m]
    if not np.isfinite(values).all():
        raise ValueError("波长、像素间距、距离和焦距必须为有限数。")
    if wavelength_m <= 0 or pixel_pitch_m <= 0:
        raise ValueError("波长和输入像素间距必须大于 0。")
    if z1_m < 0 or z2_m < 0 or focal_length_m == 0:
        raise ValueError("两段传播距离必须不小于 0，焦距不能为 0。")
    field = np.asarray(field, dtype=np.complex128)
    if field.ndim != 2 or min(field.shape) < 2 or not np.isfinite(field).all():
        raise ValueError("输入复场必须是宽高均不小于 2 的有限二维数组。")

    wl, dx, f = wavelength_m, pixel_pitch_m, focal_length_m
    # 按光路顺序右乘：先 P(z1)，再 L(f)，最后 P(z2)。
    a = 1 - z2_m / f
    b = z1_m + z2_m - z1_m * z2_m / f
    c = -1 / f
    d = 1 - z1_m / f
    height, width = field.shape
    x1 = (np.arange(width) - width // 2) * dx
    y1 = (np.arange(height) - height // 2) * dx
    sampling_notes = []
    b_tolerance = 1e-12 * max(z1_m, z2_m, abs(f))

    if abs(b) <= b_tolerance:
        # U2(x2,y2) = exp(ikL)/A * exp(i*pi*C*r2²/(lambda*A)) * U1(x2/A,y2/A)。
        # 同时改变物理采样间距，因此无需对图像插值；A<0 时成倒像。
        x2, y2 = a * x1, a * y1
        r2 = y2[:, None]**2 + x2[None, :]**2
        out = field / a * np.exp(1j * np.pi * c * r2 / (wl * a))
        method = "imaging_limit"
    else:
        x2 = (np.arange(width) - width // 2) * wl * b / (width * dx)
        y2 = (np.arange(height) - height // 2) * wl * b / (height * dx)
        r1 = y1[:, None]**2 + x1[None, :]**2
        r2 = y2[:, None]**2 + x2[None, :]**2
        integrand = field * np.exp(1j * np.pi * a * r1 / (wl * b))
        integral = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(integrand))) * dx**2
        out = integral * np.exp(1j * np.pi * d * r2 / (wl * b)) / (1j * wl * b)
        method = "collins_fft"
        # 检查输入二次相位的相邻采样变化；这里只能预警，不能证明数值收敛。
        max_step = max(np.max(np.abs(np.diff(x1**2))), np.max(np.abs(np.diff(y1**2))))
        chirp_ratio = abs(a) * max_step / (wl * abs(b))
        if chirp_ratio > 1:
            sampling_notes.append(
                "输入二次相位可能欠采样（尤其接近成像面时）。请减小输入像素间距，"
                "并以相同物理视场的更高分辨率输入比较结果；能量守恒不等于采样收敛。"
            )

    # x2/y2 可能递减（负 B 或负倍率），连同复场翻转，统一按递增坐标输出。
    if x2[1] < x2[0]:
        x2, y2 = x2[::-1].copy(), y2[::-1].copy()
        out = out[::-1, ::-1].copy()
    out *= np.exp(2j * np.pi * (z1_m + z2_m) / wl)
    dx_out, dy_out = abs(float(x2[1] - x2[0])), abs(float(y2[1] - y2[0]))
    info = {
        "method": method, "abcd": [[a, b], [c, d]],
        "wavelength_m": wl, "input_pixel_pitch_m": dx,
        "z1_m": z1_m, "z2_m": z2_m, "focal_length_m": f,
        "shape_hw": [height, width],
        "output_pixel_pitch_x_m": dx_out, "output_pixel_pitch_y_m": dy_out,
        "output_field_width_m": width * dx_out, "output_field_height_m": height * dy_out,
        "input_power": float(np.sum(np.abs(field)**2) * dx**2),
        "output_power": float(np.sum(np.abs(out)**2) * dx_out * dy_out),
        "phase_convention": "exp(+ikz), includes longitudinal carrier; radians in [-pi,pi]",
        "sampling_notes": sampling_notes,
    }
    for note in sampling_notes:
        warnings.warn(note, RuntimeWarning, stacklevel=2)
    return out, x2, y2, info


def _extent_mm(x: np.ndarray, y: np.ndarray) -> list[float]:
    dx, dy = x[1] - x[0], y[1] - y[0]
    return [float(x[0]-dx/2)*1e3, float(x[-1]+dx/2)*1e3,
            float(y[-1]+dy/2)*1e3, float(y[0]-dy/2)*1e3]


def save_results(
    directory: Path, intensity: np.ndarray, field: np.ndarray,
    output: np.ndarray, x: np.ndarray, y: np.ndarray, info: dict, show: bool,
) -> None:
    import matplotlib.pyplot as plt

    directory.mkdir(parents=True, exist_ok=True)
    output_intensity, output_phase = np.abs(output)**2, np.angle(output)
    peak = float(output_intensity.max())
    display_intensity = output_intensity / peak if peak else output_intensity
    # PNG 是便于查看的显示图；result.npz 保留未做显示归一化的强度和复场。
    Image.fromarray(np.rint(display_intensity*65535).astype(np.uint16)).save(directory / "output_intensity.png")
    Image.fromarray(np.rint((output_phase+np.pi)/(2*np.pi)*65535).astype(np.uint16)).save(directory / "output_phase.png")
    np.savez_compressed(
        directory / "result.npz", input_intensity=intensity, input_phase=np.angle(field),
        input_complex_field=field, output_complex_field=output,
        output_intensity=output_intensity, output_phase=output_phase, x_m=x, y_m=y,
    )
    info.update({"intensity_png_peak": peak, "phase_png_mapping": "0 -> -pi; 65535 -> +pi"})
    (directory / "parameters.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")

    height, width = intensity.shape
    dx = info["input_pixel_pitch_m"]
    x_in, y_in = (np.arange(width)-width//2)*dx, (np.arange(height)-height//2)*dx
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), constrained_layout=True)
    items = [
        (intensity, "Input intensity", "gray", _extent_mm(x_in, y_in), 0, 1),
        (np.angle(field), "Input phase (rad)", "twilight", _extent_mm(x_in, y_in), -np.pi, np.pi),
        (display_intensity, "Output intensity / peak", "gray", _extent_mm(x, y), 0, 1),
        (output_phase, "Output phase (rad)", "twilight", _extent_mm(x, y), -np.pi, np.pi),
    ]
    for ax, (data, title, cmap, extent, vmin, vmax) in zip(axes.flat, items):
        im = ax.imshow(data, cmap=cmap, extent=extent, vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.set(title=title, xlabel="x (mm)", ylabel="y (mm)")
        fig.colorbar(im, ax=ax, shrink=0.8)
    fig.suptitle(
        f"Collins: z1={info['z1_m']*1e3:g} mm -> f={info['focal_length_m']*1e3:g} mm"
        f" -> z2={info['z2_m']*1e3:g} mm"
    )
    fig.savefig(directory / "overview.png", dpi=160)
    if show:
        plt.show()
    plt.close(fig)


def main() -> None:
    if INPUT_IMAGE:
        image_path = Path(INPUT_IMAGE).expanduser()
        if not image_path.is_absolute():
            image_path = BASE_DIR / image_path
        intensity = load_intensity(image_path)
        source = str(image_path)
    else:
        intensity = demo_intensity(DEMO_SHAPE)
        source = "built-in asymmetric demo"
    field = build_input_field(intensity, PHASE_MODE, UNIFORM_PHASE_RAD, RANDOM_SEED)
    output, x, y, info = propagate_single_lens(
        field, wavelength_m=WAVELENGTH_M, pixel_pitch_m=PIXEL_PITCH_M,
        z1_m=Z1_M, z2_m=Z2_M, focal_length_m=FOCAL_LENGTH_M,
    )
    info.update({"input_source": source, "phase_mode": PHASE_MODE,
                 "uniform_phase_rad": UNIFORM_PHASE_RAD, "random_seed": RANDOM_SEED})
    directory = Path(OUTPUT_DIR).expanduser()
    if not directory.is_absolute():
        directory = BASE_DIR / directory
    print(f"计算完成：输入 {field.shape[1]} x {field.shape[0]}，方法 {info['method']}")
    print(f"输出像素间距：x={info['output_pixel_pitch_x_m']*1e6:.6g} um，"
          f"y={info['output_pixel_pitch_y_m']*1e6:.6g} um")
    save_results(directory, intensity, field, output, x, y, info, SHOW_FIGURE)
    print(f"结果已保存：{directory.resolve()}")


if __name__ == "__main__":
    main()
