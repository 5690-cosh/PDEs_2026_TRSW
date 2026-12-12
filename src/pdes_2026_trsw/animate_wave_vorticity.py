#!/usr/bin/env python3
"""Animate TRSW free-surface waves, relative vorticity, and velocity streamlines.

This diagnostic is designed to separate:
  * xi(x,y,t): free-surface/thickness adjustment and wave propagation;
  * zeta(x,y,t): signed rotational response;
  * instantaneous velocity streamlines, coloured by speed.

All three panels use the same saved time index. Streamlines are instantaneous
Eulerian curves, not fluid-parcel trajectories.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import matplotlib.animation as animation
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
import numpy as np
import xarray as xr

RUN_DIR = "nx128_dt0p0025_save010"


def parse_args():
    p=argparse.ArgumentParser(description="Animate xi, relative vorticity, and velocity streamlines")
    p.add_argument("--case", required=True)
    p.add_argument("--experiments-dir", type=Path, default=Path("experiments"))
    p.add_argument("--run-dir", default=RUN_DIR)
    p.add_argument("--input", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--frame-step", type=int, default=2)
    p.add_argument("--fps", type=int, default=15)
    p.add_argument("--dpi", type=int, default=150)
    p.add_argument("--stream-density", type=float, default=1.0)
    p.add_argument("--xi-limit", type=float, default=None, help="Fixed symmetric xi colour limit")
    p.add_argument("--vorticity-limit", type=float, default=None, help="Fixed symmetric zeta colour limit")
    p.add_argument("--speed-limit", type=float, default=None, help="Fixed maximum streamline speed colour")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def resolve(a):
    nc=a.input or a.experiments_dir/a.case/a.run_dir/f"trsw_{a.case}.nc"
    out=a.output or nc.parent/f"{a.case}_wave_vorticity_velocity.gif"
    return nc,out


def pick(ds,names,kind):
    for n in names:
        if n in ds.variables: return n
    raise KeyError(f"Missing {kind}; tried {names}. Available: {sorted(ds.variables)}")


def time_first(da,tname):
    order=(tname,)+tuple(d for d in da.dims if d!=tname)
    a=np.asarray(da.transpose(*order).values,float)
    if a.ndim!=3: raise ValueError(f"{da.name}: expected 3-D field, got {a.shape}")
    return a


def centre(a,ny,nx):
    if a.shape[1:]==(ny,nx): return a
    if a.shape[1:]==(ny,nx+1): return .5*(a[:,:,:-1]+a[:,:,1:])
    if a.shape[1:]==(ny+1,nx): return .5*(a[:,:-1,:]+a[:,1:,:])
    if a.shape[1:]==(nx+1,ny): return (.5*(a[:,:-1,:]+a[:,1:,:])).transpose(0,2,1)
    if a.shape[1:]==(nx,ny+1): return (.5*(a[:,:,:-1]+a[:,:,1:])).transpose(0,2,1)
    raise ValueError(f"Cannot map velocity shape {a.shape} to scalar grid {(ny,nx)}")


def coord(ds,names,n):
    for name in names:
        if name in ds.variables:
            a=np.asarray(ds[name].values,float).squeeze()
            if a.ndim==1 and a.size==n: return a
    return np.arange(n,dtype=float)


def load(nc):
    if not nc.is_file(): raise FileNotFoundError(nc)
    with xr.open_dataset(nc) as ds:
        tn=pick(ds,("time","t"),"time")
        xin=pick(ds,("xi","surface_elevation","thickness_anomaly"),"xi")
        zn=pick(ds,("relative_vorticity","zeta"),"relative vorticity")
        un=pick(ds,("u","u_velocity","velocity_x"),"u")
        vn=pick(ds,("v","v_velocity","velocity_y"),"v")
        t=np.asarray(ds[tn].values,float).squeeze()
        xi=time_first(ds[xin],tn); z=time_first(ds[zn],tn)
        if xi.shape != z.shape: raise ValueError(f"xi {xi.shape} and zeta {z.shape} must share scalar-grid shape")
        ny,nx=xi.shape[1:]
        u=centre(time_first(ds[un],tn),ny,nx); v=centre(time_first(ds[vn],tn),ny,nx)
        x=coord(ds,("x","xc","x_center"),nx); y=coord(ds,("y","yc","y_center"),ny)
    for name,a in (("time",t),("xi",xi),("zeta",z),("u",u),("v",v)):
        if not np.all(np.isfinite(a)): raise ValueError(f"{name} contains non-finite values")
    return t,x,y,xi,z,u,v


def symmetric_limit(field,specified):
    lim=float(np.max(np.abs(field))) if specified is None else float(specified)
    return lim if np.isfinite(lim) and lim>0 else 1e-12


def create_wave_vorticity_animation(t,x,y,xi,z,u,v,*,case,frame_step=2,fps=15,
        stream_density=1.0,xi_limit=None,vorticity_limit=None,speed_limit=None):
    """Create synchronized xi, zeta, and velocity-streamline panels."""
    frames=np.arange(0,len(t),frame_step)
    xilim=symmetric_limit(xi,xi_limit); zlim=symmetric_limit(z,vorticity_limit)
    speed=np.hypot(u,v); slim=float(np.max(speed)) if speed_limit is None else float(speed_limit)
    slim=slim if np.isfinite(slim) and slim>0 else 1e-12
    fig,axs=plt.subplots(1,3,figsize=(15,4.8),constrained_layout=True)
    norm_xi=TwoSlopeNorm(vmin=-xilim,vcenter=0,vmax=xilim)
    norm_z=TwoSlopeNorm(vmin=-zlim,vcenter=0,vmax=zlim)
    norm_s=Normalize(vmin=0,vmax=slim)
    mxi=axs[0].pcolormesh(x,y,xi[frames[0]],shading="auto",cmap="RdBu_r",norm=norm_xi)
    mz=axs[1].pcolormesh(x,y,z[frames[0]],shading="auto",cmap="RdBu_r",norm=norm_z)
    fig.colorbar(mxi,ax=axs[0],pad=.02,label=r"$\xi$")
    fig.colorbar(mz,ax=axs[1],pad=.02,label=r"Relative vorticity $\zeta$")
    sm=plt.cm.ScalarMappable(norm=norm_s,cmap="viridis"); sm.set_array([])
    fig.colorbar(sm,ax=axs[2],pad=.02,label=r"Speed $|\mathbf{u}|$")
    for ax,title in zip(axs,(r"Free-surface anomaly $\xi$",r"Relative vorticity $\zeta$","Velocity streamlines")):
        ax.set_title(title); ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_aspect("equal",adjustable="box"); ax.set_xlim(x.min(),x.max()); ax.set_ylim(y.min(),y.max())
    fig.suptitle("")
    dynamic=[]
    def clear_stream():
        while dynamic:
            a=dynamic.pop()
            try:a.remove()
            except (ValueError,AttributeError):pass
    def draw_stream(i):
        clear_stream()
        if np.max(speed[i])<=0:return
        old_patches=set(axs[2].patches)
        st=axs[2].streamplot(x,y,u[i],v[i],color=speed[i],cmap="viridis",norm=norm_s,
                             density=stream_density,linewidth=.8,arrowsize=.8,integration_direction="both")
        dynamic.append(st.lines)
        dynamic.extend([p for p in axs[2].patches if p not in old_patches])
    def update(i):
        i=int(i); mxi.set_array(xi[i].ravel()); mz.set_array(z[i].ravel()); draw_stream(i)
        fig.suptitle(f"{case}: wave, vorticity and velocity structure, t = {t[i]:.3f}")
        return mxi,mz
    update(frames[0])
    anim=animation.FuncAnimation(fig,update,frames=frames,interval=1000/fps,blit=False,repeat=True)
    return fig,anim


def save(anim,out,fps,dpi):
    out.parent.mkdir(parents=True,exist_ok=True)
    if out.suffix.lower()==".gif": writer=animation.PillowWriter(fps=fps)
    elif out.suffix.lower()==".mp4":
        if not animation.writers.is_available("ffmpeg"): raise RuntimeError("MP4 output requires FFmpeg")
        writer=animation.FFMpegWriter(fps=fps,bitrate=2800)
    else: raise ValueError("Output must end in .gif or .mp4")
    anim.save(out,writer=writer,dpi=dpi)


def main():
    a=parse_args(); nc,out=resolve(a)
    if out.exists() and not a.overwrite: raise FileExistsError(f"{out} exists; use --overwrite")
    t,x,y,xi,z,u,v=load(nc)
    fig,anim=create_wave_vorticity_animation(t,x,y,xi,z,u,v,case=a.case,frame_step=a.frame_step,fps=a.fps,
        stream_density=a.stream_density,xi_limit=a.xi_limit,vorticity_limit=a.vorticity_limit,speed_limit=a.speed_limit)
    save(anim,out,a.fps,a.dpi); plt.close(fig)
    print(f"Input: {nc}\nSaved: {out}\nPanels: xi | relative vorticity | velocity streamlines")

if __name__=="__main__": main()
