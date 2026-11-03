import math
import numpy as np
import torch
from src.asm import angular_spectrum_propagate, thin_lens_phase
from src.sequential import trajectory


def gaussian(n=256, dx=4e-6, w=60e-6):
    x=(torch.arange(n,dtype=torch.float64)-n//2)*dx
    y,x=torch.meshgrid(x,x,indexing="ij")
    return torch.exp(-(x*x+y*y)/w**2).to(torch.complex128), x, y


def test_first_leg_matches_analytic_gaussian_expansion():
    wl,dx,f,w=532e-9,4e-6,.05,60e-6
    u,x,y=gaussian(w=w)
    widths=[]
    for z,v in trajectory(u,np.linspace(0,f,6),wavelength=wl,dx=dx,f=f):
        intensity=abs(v)**2
        measured=float(torch.sqrt(2*torch.sum(intensity*(x*x+y*y))/torch.sum(intensity)))
        expected=w*math.sqrt(1+(wl*z/(math.pi*w*w))**2)
        assert math.isclose(measured,expected,rel_tol=1e-5)
        widths.append(measured)
    assert np.all(np.diff(widths)>0)


def test_observation_count_does_not_change_f_2f_f_chain():
    wl,dx,f=532e-9,4e-6,.05
    u,_,_=gaussian()
    lens=thin_lens_phase(256,wavelength_m=wl,dx_m=dx,focal_length_m=f,dtype=u.dtype)
    def p(v,z):
        return angular_spectrum_propagate(v,wavelength_m=wl,dx_m=dx,distance_m=z,model="paraxial")
    expected=p(p(p(u,f)*lens,2*f)*lens,f)
    got=list(trajectory(u,np.linspace(0,4*f,21),wavelength=wl,dx=dx,f=f))[-1][1]
    assert torch.allclose(got,expected,atol=1e-9,rtol=1e-9)


def test_aperture_preserves_complex_field_inside_and_zeroes_outside():
    u,x,y=gaussian()
    ap=dict(enabled=True,position_z_m=0,diameter_m=100e-6,center_x_m=20e-6)
    v=next(trajectory(u,[0],wavelength=532e-9,dx=4e-6,f=.05,aperture=ap))[1]
    outside=(x-20e-6)**2+y*y>(51e-6)**2
    inside=(x-20e-6)**2+y*y<(49e-6)**2
    assert torch.count_nonzero(v[outside])==0
    assert torch.equal(v[inside],u[inside])


def test_saved_window_does_not_become_a_propagation_aperture(tmp_path):
    from src.sequential import run_sequential
    cfg=dict(n=32,padding_factor=4,output_n=32,sample_count=5,
             device="cpu",save_overview=False,save_raw_complex=True)
    result=run_sequential(cfg,tmp_path)
    assert result["computed_n"]==128
    assert np.load(tmp_path/"intensity_raw"/"04_z0200.0mm.npy").shape==(32,32)
    import csv
    with (tmp_path/"sampling_positions.csv").open() as h:
        rows=list(csv.DictReader(h))
    assert all(abs(float(r["total_power_w"])-.001)<1e-8 for r in rows)
    assert all(float(r["dx_m"])==2e-6 for r in rows)
