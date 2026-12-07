# Linux 服务器迁移

主仓库 `yiqing1218/collins_4f_sampler` 可匿名克隆。递归克隆还需要服务器上的 GitHub 账号或部署凭据有权读取私有子模块 `yiqing1218/NH-Collins`。安装 Git 和 Python 3.12 后，在 Linux shell 执行：

```bash
git clone --recurse-submodules https://github.com/yiqing1218/collins_4f_sampler.git
cd collins_4f_sampler
git submodule status --recursive

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export MPLBACKEND=Agg

python -m pytest tests -q
python run_4f_collins.py --config configs/features_smoke.json --out outputs/server_smoke/4f
python run_ol_figures.py --config configs/ol_figures_smoke.json --out outputs/server_smoke/ol
```

已经克隆的仓库在拉取新提交后执行 `git submodule update --init --recursive`，使 `NH` 和 `reference_sources/neural-3d-holography` 与主项目记录的版本一致。后者是上游参考仓库。

NH 的 B01 仿真可在同一个虚拟环境中启动。参数与运行方式见 [NH B01 指南](../NH/docs/B01_CODE_GUIDE.md)。

```bash
python -m pip install -r NH/requirements_b01.txt
(cd NH && python run_b01.py --help)
```

上面的 4F 和 OL 配置都使用 CPU 与小网格。正式 GPU 实验需安装与服务器 NVIDIA 驱动匹配的 PyTorch，并用 `python -c "import torch; print(torch.cuda.is_available())"` 检查。相机和 SLM 实验还需实际设备及对应 SDK。

迁移前的 NH 测试覆盖 `tests_3d`、`tests_b01` 和 `fig4_simulation/tests`，共通过 336 项，有 1 项失败。失败项 `tests_3d/test_b01.py::test_segment_zero_padding_removes_periodic_boundary_mismatch` 中，ASM 零填充后的误差约为周期边界误差的 48%，测试要求低于 20%。

原始实验数据、模型权重、历史复场、运行日志和优化断点如需复用，请单独复制到服务器，保留原有目录对应关系。遇到引用 Windows 盘符的实验配置或历史脚本，请先换成服务器上的路径。CDI–ASM 的复现命令和已保存的实验摘要见[实验说明](../experiments/cdi_asm_accuracy/README.md)，完整结果审计脚本还需要原始数组和日志。
