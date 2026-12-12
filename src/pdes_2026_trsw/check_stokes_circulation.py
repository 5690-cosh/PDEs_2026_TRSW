"""Independent Stokes circulation check for TRSW material contours.

Reads full or prognostic-only NetCDF; tracks the SAME initial material
ellipses and buoyancy-level control as material_contour_kelvin_updated.py.
Computes independently:
  Gamma_line = epsilon * integral_C u.dl + f0 * polygon_area
  Gamma_area = integral_S (f0 + epsilon*zeta) dA
  Stokes_error_model = Gamma_line - Gamma_area_model
  Stokes_error_independent = Gamma_line - Gamma_area_independent

For independence, zeta is reconstructed by finite differences of cell-centred
velocities, NOT imported from the existing TRSW relative-vorticity operator.
This compares both the model-consistent and independent curl reconstructions
against the same circulation line integral and polygon quadrature; it does NOT prove discrete PV-budget closure.

Example:
 python check_stokes_circulation.py --input experiments/S0_B1/nx128_dt0p0025_save010/trsw_S0_B1.nc --output S0_B1_stokes.csv --markers 512 --substeps 8 --quadrature 4 --times 0 5 10 15 20
"""
import argparse
import csv
from pathlib import Path
import numpy as np
from netCDF4 import Dataset
from matplotlib.path import Path as MPath


def read(ds, name, k=None):
    if name not in ds.variables:
        raise ValueError('Missing NetCDF variable: '+name)
    v = np.ma.asarray(ds.variables[name][:] if k is None else ds.variables[name][k])
    if np.any(np.ma.getmaskarray(v)):
        raise ValueError('Masked values in '+name)
    a=np.asarray(v,dtype=float)
    if not np.all(np.isfinite(a)):
        raise ValueError('Nonfinite values in '+name)
    return a


def interp(field, x, y, pts, clamp=False):
    xx,yy=pts[:,0],pts[:,1]
    if not clamp and np.any((xx<x[0]-1e-10)|(xx>x[-1]+1e-10)|
                            (yy<y[0]-1e-10)|(yy>y[-1]+1e-10)):
        raise ValueError('Point outside interpolation grid')
    xx=np.clip(xx,x[0],x[-1]); yy=np.clip(yy,y[0],y[-1])
    i=np.clip(np.searchsorted(x,xx,side='right')-1,0,len(x)-2)
    j=np.clip(np.searchsorted(y,yy,side='right')-1,0,len(y)-2)
    a=(xx-x[i])/(x[i+1]-x[i]);b=(yy-y[j])/(y[j+1]-y[j])
    return ((1-a)*(1-b)*field[i,j]+a*(1-b)*field[i+1,j]
            +(1-a)*b*field[i,j+1]+a*b*field[i+1,j+1])


def velocity(pts,u,v,x,y,xu,yv):
    pu=pts.copy();pu[:,1]=np.clip(pu[:,1],y[0],y[-1])
    pv=pts.copy();pv[:,0]=np.clip(pv[:,0],x[0],x[-1])
    return np.column_stack((interp(u,xu,y,pu),interp(v,x,yv,pv)))


def advance(pts,u0,v0,u1,v1,x,y,xu,yv,dt,substeps):
    h=dt/substeps;out=pts.copy()
    for k in range(substeps):
        w=k/substeps
        def f(q,a):
            if np.any((q[:,0]<xu[0]-1e-9)|(q[:,0]>xu[-1]+1e-9)|
                      (q[:,1]<yv[0]-1e-9)|(q[:,1]>yv[-1]+1e-9)):
                raise ValueError('Material marker crossed physical wall')
            return velocity(q,(1-a)*u0+a*u1,(1-a)*v0+a*v1,x,y,xu,yv)
        k1=f(out,w);k2=f(out+h*k1/2,w+.5/substeps)
        k3=f(out+h*k2/2,w+.5/substeps);k4=f(out+h*k3,w+1/substeps)
        out+=h*(k1+2*k2+2*k3+k4)/6
    return out


def ellipse(cx,cy,a,b,n):
    phi=np.linspace(0,2*np.pi,n,endpoint=False)
    return np.column_stack((cx+a*np.cos(phi),cy+b*np.sin(phi)))


def polygon_area(pts):
    q=np.roll(pts,-1,axis=0)
    return float(.5*np.sum(pts[:,0]*q[:,1]-q[:,0]*pts[:,1]))


def level_contour(theta,x,y,n):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    level=(float(theta.min())+float(theta.max()))/2
    fig,ax=plt.subplots()
    try:
        c=ax.contour(x,y,theta.T,levels=[level]); candidates=[]
        for path in c.get_paths():
            for poly in path.to_polygons():
                if len(poly)>=4 and np.linalg.norm(poly[0]-poly[-1])<1e-8:
                    if MPath(poly).contains_point((0,0)):
                        candidates.append(poly[:-1])
        if not candidates:raise ValueError('No closed mid-buoyancy contour enclosing origin')
        p=max(candidates,key=lambda a:abs(polygon_area(a)))
        if polygon_area(p)<0:p=p[::-1]
        p=np.vstack((p,p[0]));length=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
        sample=np.linspace(0,length[-1],n,endpoint=False)
        return np.column_stack((np.interp(sample,length,p[:,0]),np.interp(sample,length,p[:,1])))
    finally:plt.close(fig)


def independent_zeta(u,v,dx,dy):
    """Independent cell-centred velocity curl; second-order one-sided edges."""
    uc=.5*(u[:-1,:]+u[1:,:]);vc=.5*(v[:,:-1]+v[:,1:])
    return np.gradient(vc,dx,axis=0,edge_order=2)-np.gradient(uc,dy,axis=1,edge_order=2)


def polygon_integral(pts,field,x,y,dx,dy,q):
    """Fractional coverage using q-by-q subcell samples and cell-constant zeta."""
    poly=MPath(np.vstack((pts,pts[0])),closed=True)
    ix=np.where((x+dx/2>=pts[:,0].min())&(x-dx/2<=pts[:,0].max()))[0]
    iy=np.where((y+dy/2>=pts[:,1].min())&(y-dy/2<=pts[:,1].max()))[0]
    offsets=(np.arange(q)+.5)/q-.5
    ox,oy=np.meshgrid(offsets,offsets,indexing='ij')
    total=0.
    for i in ix:
        for j in iy:
            samples=np.column_stack((x[i]+dx*ox.ravel(),y[j]+dy*oy.ravel()))
            count=np.count_nonzero(poly.contains_points(samples))
            total+=field[i,j]*dx*dy*count/(q*q)
    return float(total)


def line_circulation(pts,u,v,x,y,xu,yv,epsilon,f0):
    nxt=np.roll(pts,-1,axis=0);mid=(pts+nxt)/2
    return float(epsilon*np.sum(velocity(mid,u,v,x,y,xu,yv)*(nxt-pts))
                 +f0*polygon_area(pts))


def make_row(time, contour, area, line, independent, model, curl_integral):
    # Preserve original output names for backward compatibility.
    # The original 'circulation_area' is the independent-curl estimate.
    return dict(
        time=float(time), contour=contour, area=float(area),
        circulation_line=float(line), circulation_area=float(independent),
        stokes_residual=float(line-independent),
        normalized_stokes_residual=abs(line-independent)/max(abs(line),abs(independent),1e-12),
        circulation_area_model=float(model),
        stokes_residual_model=float(line-model),
        normalized_stokes_residual_model=abs(line-model)/max(abs(line),abs(model),1e-12),
        circulation_area_independent=float(independent),
        stokes_residual_independent=float(line-independent),
        normalized_stokes_residual_independent=abs(line-independent)/max(abs(line),abs(independent),1e-12),
        model_minus_independent_area=float(model-independent),
        model_minus_independent_vorticity_integral=float(curl_integral),
    )


def run(path,output,markers=512,substeps=8,quadrature=4,times=(0,5,10,15,20)):
    rows=[]
    with Dataset(path) as ds:
        t=read(ds,'time');x=read(ds,'x');y=read(ds,'y');xu=read(ds,'x_u');yv=read(ds,'y_v')
        if len(t)<2 or np.any(np.diff(t)<=0):raise ValueError('Invalid times')
        dx=float(np.diff(x).mean());dy=float(np.diff(y).mean())
        eps=float(ds.getncattr('epsilon'));f0=float(ds.getncattr('f0'))
        theta0=read(ds,'gamma',0).T**2 if 'gamma' in ds.variables else read(ds,'theta',0).T
        contours={'left_end':ellipse(-1.5,0,.65,.75,markers),
                  'right_end':ellipse(1.5,0,.65,.75,markers),
                  'centre':ellipse(0,0,.8,.6,markers),
                  'full_filament':ellipse(0,0,2.2,1.,markers),
                  'buoyancy_level_control':level_contour(theta0,x,y,markers)}
        u0=read(ds,'u',0).T;v0=read(ds,'v',0).T
        selected=set(int(np.argmin(abs(t-s))) for s in times if t[0]<=s<=t[-1])
        for k,time in enumerate(t):
            if k:
                u1=read(ds,'u',k).T;v1=read(ds,'v',k).T
                for name,pts in contours.items():
                    contours[name]=advance(pts,u0,v0,u1,v1,x,y,xu,yv,float(t[k]-t[k-1]),substeps)
                u0,v0=u1,v1
            if k not in selected:continue
            from solid_wall_operators import relative_vorticity
            zeta_independent=independent_zeta(u0,v0,dx,dy)
            zeta_model=relative_vorticity(u0,v0,dx,dy)
            if zeta_model.shape!=zeta_independent.shape:
                raise ValueError('Model vorticity shape differs from independent curl')
            if not np.all(np.isfinite(zeta_model)):
                raise ValueError('Nonfinite model vorticity')
            absolute_independent=f0+eps*zeta_independent
            absolute_model=f0+eps*zeta_model
            zeta_difference=zeta_model-zeta_independent
            for name,pts in contours.items():
                A=polygon_area(pts)
                if A<=0:raise ValueError(f'{name}: invalid contour orientation at t={time}')
                gl=line_circulation(pts,u0,v0,x,y,xu,yv,eps,f0)
                ga_ind=polygon_integral(pts,absolute_independent,x,y,dx,dy,quadrature)
                ga_model=polygon_integral(pts,absolute_model,x,y,dx,dy,quadrature)
                curl_diff=polygon_integral(pts,zeta_difference,x,y,dx,dy,quadrature)
                rows.append(make_row(time,name,A,gl,ga_ind,ga_model,curl_diff))
            # Independent wall-line control: use tangential C-grid velocity
            # extrapolated to walls from adjacent face rows/columns.
            # This is an approximation and is reported separately.
            A=(xu[-1]-xu[0])*(yv[-1]-yv[0])
            # CCW: bottom east, right north, top west, left south.
            wall_relative=(np.trapz(u0[:,0],xu)+np.trapz(v0[-1,:],yv)
                           -np.trapz(u0[:,-1],xu)-np.trapz(v0[0,:],yv))
            gl=eps*wall_relative+f0*A
            ga_ind=float(np.sum(absolute_independent)*dx*dy)
            ga_model=float(np.sum(absolute_model)*dx*dy)
            curl_diff=float(np.sum(zeta_difference)*dx*dy)
            rows.append(make_row(time,'outer_boundary_control',A,gl,ga_ind,ga_model,curl_diff))
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--input',required=True);p.add_argument('--output',default='stokes_check.csv')
    p.add_argument('--markers',type=int,default=512);p.add_argument('--substeps',type=int,default=8)
    p.add_argument('--quadrature',type=int,default=4)
    p.add_argument('--times',type=float,nargs='+',default=[0,5,10,15,20])
    a=p.parse_args()
    if a.markers<16 or a.substeps<1 or a.quadrature<1:p.error('Invalid marker/substep/quadrature settings')
    rows=run(a.input,a.output,a.markers,a.substeps,a.quadrature,a.times)
    print(f'Wrote {len(rows)} Stokes comparisons to {a.output}')

if __name__=='__main__':main()
