#!/usr/bin/env python3
"""Animate TRSW velocity streamlines/quiver over signed relative vorticity."""
from __future__ import annotations
import argparse
from pathlib import Path
import matplotlib.animation as animation
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import FancyArrowPatch
import numpy as np
import xarray as xr
RUN_DIR_DEFAULT="nx128_dt0p0025_save010"

def parse_args():
    p=argparse.ArgumentParser(description="Animate velocity over relative vorticity")
    p.add_argument("--case",required=True); p.add_argument("--experiments-dir",type=Path,default=Path("experiments")); p.add_argument("--run-dir",default=RUN_DIR_DEFAULT)
    p.add_argument("--input",type=Path); p.add_argument("--output",type=Path)
    p.add_argument("--velocity-style",choices=("streamlines","quiver","both"),default="streamlines")
    p.add_argument("--stream-density",type=float,default=1.2); p.add_argument("--stride",type=int,default=8); p.add_argument("--quiver-scale",type=float,default=2.0)
    p.add_argument("--frame-step",type=int,default=1); p.add_argument("--fps",type=int,default=15); p.add_argument("--dpi",type=int,default=150); p.add_argument("--vorticity-limit",type=float)
    p.add_argument("--overwrite",action="store_true"); return p.parse_args()

def resolve(a):
    nc=a.input or a.experiments_dir/a.case/a.run_dir/f"trsw_{a.case}.nc"; out=a.output or nc.parent/f"{a.case}_velocity_vorticity.gif"; return nc,out

def pick(ds,names,kind):
    for n in names:
        if n in ds.variables:return n
    raise KeyError(f"Missing {kind}; available: {sorted(ds.variables)}")

def tf(da,tn):
    order=(tn,)+tuple(d for d in da.dims if d!=tn); a=np.asarray(da.transpose(*order).values,float)
    if a.ndim!=3:raise ValueError(f"{da.name}: expected 3-D field, got {a.shape}")
    return a

def centre(a,ny,nx):
    if a.shape[1:]==(ny,nx):return a
    if a.shape[1:]==(ny,nx+1):return .5*(a[:,:,:-1]+a[:,:,1:])
    if a.shape[1:]==(ny+1,nx):return .5*(a[:,:-1,:]+a[:,1:,:])
    if a.shape[1:]==(nx+1,ny):return (.5*(a[:,:-1,:]+a[:,1:,:])).transpose(0,2,1)
    if a.shape[1:]==(nx,ny+1):return (.5*(a[:,:,:-1]+a[:,:,1:])).transpose(0,2,1)
    raise ValueError(f"Cannot centre velocity shape {a.shape} to {(ny,nx)}")

def getcoord(ds,names,n):
    for k in names:
        if k in ds.variables:
            q=np.asarray(ds[k].values,float).squeeze()
            if q.ndim==1 and q.size==n:return q
    return np.arange(n,dtype=float)

def load(nc):
    if not nc.is_file():raise FileNotFoundError(nc)
    with xr.open_dataset(nc) as ds:
        tn=pick(ds,("time","t"),"time"); zn=pick(ds,("relative_vorticity","zeta"),"relative vorticity"); un=pick(ds,("u","u_velocity","velocity_x"),"u"); vn=pick(ds,("v","v_velocity","velocity_y"),"v")
        t=np.asarray(ds[tn].values,float).squeeze(); z=tf(ds[zn],tn); ny,nx=z.shape[1:]; u=centre(tf(ds[un],tn),ny,nx); v=centre(tf(ds[vn],tn),ny,nx)
        x=getcoord(ds,("x","xc","x_center"),nx); y=getcoord(ds,("y","yc","y_center"),ny)
    return t,x,y,u,v,z

def create_velocity_vorticity_animation(t,x,y,u,v,z,*,case,velocity_style="streamlines",stream_density=1.2,stride=8,quiver_scale=2.0,frame_step=1,fps=15,vorticity_limit=None):
    if u.shape!=z.shape or v.shape!=z.shape:raise ValueError("u, v and zeta shapes must match after centring")
    lim=float(np.max(np.abs(z))) if vorticity_limit is None else float(vorticity_limit); lim=lim if np.isfinite(lim) and lim>0 else 1e-12
    frames=np.arange(0,len(t),frame_step); X,Y=np.meshgrid(x,y); qs=(slice(None,None,stride),slice(None,None,stride))
    fig,ax=plt.subplots(figsize=(8,6.5)); norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim); mesh=ax.pcolormesh(x,y,z[frames[0]],shading="auto",cmap="RdBu_r",norm=norm)
    cb=fig.colorbar(mesh,ax=ax,pad=.02); cb.set_label(r"Relative vorticity $\zeta$"); ax.set(xlabel="x",ylabel="y"); ax.set_aspect("equal",adjustable="box"); title=ax.set_title("")
    dynamic=[]
    def clear():
        while dynamic:
            art=dynamic.pop()
            try:art.remove()
            except (ValueError,AttributeError):pass
    def draw(i):
        clear()
        if velocity_style in ("streamlines","both") and np.max(np.hypot(u[i],v[i]))>0:
            old=set(ax.patches); st=ax.streamplot(x,y,u[i],v[i],color="black",density=stream_density,linewidth=.7,arrowsize=.75,integration_direction="both")
            dynamic.append(st.lines); dynamic.extend([p for p in ax.patches if p not in old and isinstance(p,FancyArrowPatch)])
        if velocity_style in ("quiver","both"):
            dynamic.append(ax.quiver(X[qs],Y[qs],u[i][qs],v[i][qs],color="black",pivot="mid",scale=quiver_scale,width=.0018,headwidth=3,headlength=4))
    def update(i):
        i=int(i); mesh.set_array(z[i].ravel()); draw(i); title.set_text(f"{case}: {velocity_style} over relative vorticity, t = {t[i]:.3f}"); return mesh,title
    update(frames[0]); anim=animation.FuncAnimation(fig,update,frames=frames,interval=1000/fps,blit=False,repeat=True); fig.tight_layout(); return fig,anim

def save(anim,out,fps,dpi):
    out.parent.mkdir(parents=True,exist_ok=True)
    if out.suffix.lower()==".gif":w=animation.PillowWriter(fps=fps)
    elif out.suffix.lower()==".mp4":
        if not animation.writers.is_available("ffmpeg"):raise RuntimeError("MP4 requires FFmpeg")
        w=animation.FFMpegWriter(fps=fps,bitrate=2400)
    else:raise ValueError("Output must end in .gif or .mp4")
    anim.save(out,writer=w,dpi=dpi)

def main():
    a=parse_args(); nc,out=resolve(a)
    if out.exists() and not a.overwrite:raise FileExistsError(f"{out} exists; use --overwrite")
    t,x,y,u,v,z=load(nc); fig,anim=create_velocity_vorticity_animation(t,x,y,u,v,z,case=a.case,velocity_style=a.velocity_style,stream_density=a.stream_density,stride=a.stride,quiver_scale=a.quiver_scale,frame_step=a.frame_step,fps=a.fps,vorticity_limit=a.vorticity_limit)
    save(anim,out,a.fps,a.dpi); plt.close(fig); print(f"Input: {nc}\nSaved: {out}\nVelocity style: {a.velocity_style}")
if __name__=="__main__":main()
