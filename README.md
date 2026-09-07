# Collins 4F complex-field sampler — physical-coordinate version

Simulates an ideal 4F system at 21 equally spaced axial positions using an ABCD/Collins LCT model.

Key defaults: 1000×1000, 532 nm, 2 µm input pitch, f=50 mm, zero input phase, z=0:10:200 mm.

Important changes in this version:

- The input phase is identically zero (plane wave phase).
- Quantitative amplitude is never normalized and is saved as float32 NPY and float32 TIFF.
- PNG amplitude previews use one shared linear display scale across all 21 planes; no log and no per-plane normalization.
- Every B≠0 plane uses the natural single-FFT Collins sampling
  `dx_out = wavelength*abs(B)/(N*dx_in)`.
- Physical x coordinates are stored in `coordinates/*_x_m.npy`.
- `sampling_positions.csv` reports the per-plane pixel pitch, sampled physical window and power.
- `overview_amplitude_physical.png` uses a common millimetre canvas for all planes.

Run:

```bash
pip install -r requirements.txt
python run_4f_collins.py --config configs/default.json --out outputs/default
```

See `README_CN.md` for the full physical interpretation and output description.
