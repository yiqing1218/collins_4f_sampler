# Verification Results — physical-coordinate update

Verification performed after the physical-coordinate Collins/LCT refactor.

- Input phase: plane zero phase.
- Natural physical Collins output sampling implemented.
- Raw amplitude saved without per-frame normalization or logarithmic transform.
- Raw float32 amplitude NPY and float32 TIFF outputs implemented.
- Per-plane physical coordinate arrays and sampling metadata implemented.
- Shared-linear 16-bit PNG previews implemented.
- Physical-scale amplitude overview implemented.
- Known free-space longitudinal carrier phase included.

Commands used for final verification are recorded by the assistant in the development session; the full pytest suite and CLI smoke run are required to pass before packaging.
