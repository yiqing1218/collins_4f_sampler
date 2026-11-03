"""Reproducible Gaussian expansion check on a fixed observation window."""
import json
import math
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.sequential import trajectory

def padding_check():
    from src.input_field import make_initial_field
    from src.asm import angular_spectrum_propagate
    u=make_initial_field(1000)[2]
    results=[]
    for factor in (8,10):
        m=1000*factor
        v=torch.zeros((m,m),dtype=u.dtype)
        s=m//2-500
        v[s:s+1000,s:s+1000]=u
        a=angular_spectrum_propagate(v,wavelength_m=532e-9,dx_m=2e-6,distance_m=.05,model="paraxial")
        results.append(a[s:s+1000,s:s+1000].clone())
        del a,v
    error=float(torch.linalg.vector_norm(results[0]-results[1])/torch.linalg.vector_norm(results[1]))
    out=Path("outputs/diffraction_verified")
    out.mkdir(parents=True,exist_ok=True)
    report=dict(first_F_center_2mm_relative_complex_difference_pad8_vs10=error)
    (out/"padding_check.json").write_text(json.dumps(report,indent=2))
    print(report)

def main():
    out=Path("outputs/diffraction_verified")
    out.mkdir(parents=True,exist_ok=True)
    n,dx,wl,f,w=512,2e-6,532e-9,.05,60e-6
    coord=(torch.arange(n,dtype=torch.float64)-n//2)*dx
    y,x=torch.meshgrid(coord,coord,indexing="ij")
    u=torch.exp(-(x*x+y*y)/w**2).to(torch.complex128)
    fig,axes=plt.subplots(2,3,figsize=(10,7),layout="constrained")
    records=[]
    for ax,(z,v) in zip(axes.flat,trajectory(u,np.linspace(0,f,6),wavelength=wl,dx=dx,f=f)):
        intensity=abs(v)**2
        measured=float(torch.sqrt(2*(intensity*(x*x+y*y)).sum()/intensity.sum()))
        expected=w*math.sqrt(1+(wl*z/(math.pi*w*w))**2)
        records.append(dict(z_mm=z*1000,radius_um=measured*1e6,analytic_radius_um=expected*1e6))
        a=intensity.numpy()
        ax.imshow(a/a.max(),origin="lower",extent=[-n*dx/2*1e6,n*dx/2*1e6]*2,cmap="gray",vmin=0,vmax=1)
        ax.set(xlim=(-300,300),ylim=(-300,300),xlabel="x (um)",ylabel="y (um)",title=f"z={z*1000:.0f} mm; w={measured*1e6:.2f} um")
    fig.savefig(out/"gaussian_first_F.png",dpi=140)
    plt.close(fig)
    (out/"gaussian_radius.json").write_text(json.dumps(records,indent=2))
    print(json.dumps(records,indent=2))

if __name__=="__main__":
    import sys
    if "--padding-check" in sys.argv:
        padding_check()
    else:
        main()
