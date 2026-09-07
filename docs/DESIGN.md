# Design

The system is a standard ideal 4F relay: input at z=0, thin lenses at z=f and z=3f, Fourier plane at z=2f, image plane at z=4f. Twenty-one equal samples produce dz=f/5, so all five key planes are sampled exactly. Lens-plane samples are defined immediately after the lens.

Each plane is evaluated directly from the original input using the total ABCD matrix to that plane. The fixed-grid Collins implementation uses separable quadrature rather than the FFT-matched sampling form so all planes retain the same N×N physical grid. B=0 at the input and image endpoints is handled analytically (identity and parity).
