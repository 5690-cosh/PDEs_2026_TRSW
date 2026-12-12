"""Material-contour Kelvin budget, with buoyancy-level and wall controls.

python material_contour_kelvin.py --input experiments/S0_B1/run.nc --output-prefix S0_B1_kelvin

All internal arrays are (x,y); NetCDF fields are (time,y,x).
Control level sets are selected from theta at t=0, then tracked as markers.
The wall is a fixed control, evaluated via the domain integral of absolute
vorticity, not via extrapolated wall velocities.
This is a research prototype: validate marker, quadrature and grid convergence.
"""
import argparse
import csv
from contextlib import contextmanager
from pathlib import Path
import numpy as np
from netCDF4 import Dataset
from matplotlib.path import Path as PolygonPath
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def ellipse(cx,cy,a,b,n):
    z=np.linspace(0,2*np.pi,n,endpoint=False)
    return np.column_stack([cx+a*np.cos(z),cy+b*np.sin(z)])


def signed_area(points):
    p=np.roll(points,-1,axis=0)
    return float(.5*np.sum(points[:,0]*p[:,1]-p[:,0]*points[:,1]))


def interpolate(field,x,y,points):
    px,py=points.T
    if np.any((px<x[0])|(px>x[-1])|(py<y[0])|(py>y[-1])):
        raise ValueError('Material contour left the interpolation grid')
    i=np.clip(np.searchsorted(x,px)-1,0,len(x)-2)
    j=np.clip(np.searchsorted(y,py)-1,0,len(y)-2)
    a=(px-x[i])/(x[i+1]-x[i]);b=(py-y[j])/(y[j+1]-y[j])
    return ((1-a)*(1-b)*field[i,j]+a*(1-b)*field[i+1,j]
            +(1-a)*b*field[i,j+1]+a*b*field[i+1,j+1])


def velocity(points,u,v,xu,y,x,yv):
    return np.column_stack((interpolate(u,xu,y,points),interpolate(v,x,yv,points)))


def advance(points,u0,v0,u1,v1,xu,y,x,yv,dt,substeps):
    pos=points.copy();h=dt/substeps
    for k in range(substeps):
        w=k/substeps
        def vel(z,a):
            return velocity(z,(1-a)*u0+a*u1,(1-a)*v0+a*v1,xu,y,x,yv)
        k1=vel(pos,w)
        pos+=h*vel(pos+.5*h*k1,w+.5/substeps)
    return pos


def circulation(points,u,v,xu,y,x,yv,epsilon,f0):
    q=np.roll(points,-1,axis=0);mid=(points+q)/2;dl=q-points
    uv=velocity(mid,u,v,xu,y,x,yv)
    return float(epsilon*np.sum(uv*dl)+f0*signed_area(points))


def source_integral(points,J,x,y,dx,dy):
    X,Y=np.meshgrid(x,y,indexing='ij')
    mask=PolygonPath(np.vstack((points,points[0])),closed=True).contains_points(
        np.column_stack((X.ravel(),Y.ravel())))
    return float(.5*np.sum(J.ravel()[mask])*dx*dy)


def buoyancy_level(theta,x,y,n,level=None,centre=(0.,0.)):
    """Extract a closed initial isotherm surrounding the cold-filament centre."""
    if level is None:
        level=float((np.min(theta)+np.max(theta))/2)
    fig,ax=plt.subplots()
    try:
        contour=ax.contour(x,y,theta.T,levels=[level])
        paths=contour.get_paths()
        candidates=[]
        for path in paths:
            for segment in path.to_polygons():
                if len(segment)<4 or np.linalg.norm(segment[0]-segment[-1])>1e-8:
                    continue
                p=segment[:-1]
                if PolygonPath(segment,closed=True).contains_point(centre):
                    candidates.append(p)
        if not candidates:
            raise ValueError('No closed buoyancy level enclosing filament centre; specify --buoyancy-level')
        p=max(candidates,key=lambda a:abs(signed_area(a)))
        if signed_area(p)<0:p=p[::-1]
        closed=np.vstack((p,p[0]));length=np.linalg.norm(np.diff(closed,axis=0),axis=1)
        s=np.r_[0,np.cumsum(length)]
        if s[-1]<=0:raise ValueError('Degenerate buoyancy contour')
        sample=np.linspace(0,s[-1],n,endpoint=False)
        result=np.column_stack((np.interp(sample,s,closed[:,0]),np.interp(sample,s,closed[:,1])))
        return result,level
    finally:
        plt.close(fig)


def read(ds,name,k):
    if name not in ds.variables:raise ValueError(f'Missing variable {name}')
    v=np.ma.asarray(ds.variables[name][k])
    if np.any(np.ma.getmaskarray(v)):raise ValueError(f'Masked values in {name}')
    a=np.asarray(v,dtype=float).T
    if not np.all(np.isfinite(a)):raise ValueError(f'Nonfinite values in {name}')
    return a


@contextmanager
def solver_metadata(ds):
    import parameters as p
    names=('nx','ny','dx','dy','D_ref','epsilon','f0','C_theta','C_gamma')
    missing=[n for n in names if n not in ds.ncattrs()]
    if missing: raise ValueError(f'Missing RHS model metadata: {missing}')
    old={n:getattr(p,n) for n in names}
    try:
        for n in names:
            value=ds.getncattr(n)
            setattr(p,n,int(value) if n in ('nx','ny') else float(value))
        yield p
    finally:
        for n,value in old.items():setattr(p,n,value)


def reconstruct(ds,k,p,dx,dy):
    import solid_wall_operators as op
    import trsw_rk4 as rk
    u,v,xi,gamma=(read(ds,name,k) for name in ('u','v','xi','gamma'))
    D=p.D_ref+xi
    if np.any(D<=0):raise ValueError('Nonpositive thickness')
    theta=gamma**2
    J=op.signed_jacobian(D,theta,dx,dy,p.C_theta)
    zeta=op.relative_vorticity(u,v,dx,dy)
    ut,vt,Dt,_=rk.solve(u,v,xi,gamma)
    zeta_t=op.relative_vorticity(ut,vt,dx,dy)
    q=(p.f0+p.epsilon*zeta)/D
    q_t=p.epsilon*zeta_t/D-q*Dt/D
    material=q_t+op.material_advection(q,u,v,dx,dy,trace=None)
    return dict(u=u,v=v,D=D,theta=theta,J=J,zeta=zeta,material=material)


def integrate_polygon(points,fields,x,y,dx,dy,quadrature):
    # Fractional cell coverage by subcell midpoints, with cell-constant fields.
    path=PolygonPath(np.vstack((points,points[0])),closed=True)
    ix=np.where((x+dx/2>=points[:,0].min())&(x-dx/2<=points[:,0].max()))[0]
    iy=np.where((y+dy/2>=points[:,1].min())&(y-dy/2<=points[:,1].max()))[0]
    out={name:0. for name in fields}
    off=(np.arange(quadrature)+.5)/quadrature-.5
    ox,oy=np.meshgrid(off,off,indexing='ij')
    for i in ix:
        for j in iy:
            samples=np.column_stack((x[i]+dx*ox.ravel(),y[j]+dy*oy.ravel()))
            count=np.count_nonzero(path.contains_points(samples))
            if count:
                w=count*dx*dy/(quadrature**2)
                for name,f in fields.items():out[name]+=float(f[i,j])*w
    return out


def make_row(t,name,area,G,G0,instant,acc):
    positive=instant['positive'];negative=instant['negative']
    denom=positive-negative
    return dict(time=float(t),contour=name,area=area,circulation=G,
        delta_circulation=G-G0,jacobian_half_integral=instant['J_half'],
        positive_jacobian_half_integral=positive,negative_jacobian_half_integral=negative,
        cancellation_index=1-abs(instant['J_half'])/denom if denom>1e-14 else np.nan,
        rhs_pv_generation_integral=instant['Fq'],
        integrated_pv_budget_residual=instant['Rq'],
        accumulated_forcing=acc['J_half'],accumulated_rhs_pv_generation=acc['Fq'],
        accumulated_pv_budget_residual=acc['Rq'],
        kelvin_residual=G-G0-acc['J_half'],kelvin_rhs_residual=G-G0-acc['Fq'])


def run(path,prefix,markers=128,substeps=4,level=None,quadrature=2):
    prefix=Path(prefix);prefix.parent.mkdir(parents=True,exist_ok=True)
    with Dataset(path) as ds, solver_metadata(ds) as p:
        t=np.asarray(ds.variables['time'][:],dtype=float)
        x=np.asarray(ds.variables['x'][:],dtype=float)
        y=np.asarray(ds.variables['y'][:],dtype=float)
        xu=np.asarray(ds.variables['x_u'][:],dtype=float)
        yv=np.asarray(ds.variables['y_v'][:],dtype=float)
        if len(t)<2 or np.any(np.diff(t)<=0):raise ValueError('Invalid time axis')
        dx=float(np.diff(x).mean());dy=float(np.diff(y).mean())
        eps=float(ds.getncattr('epsilon'));f0=float(ds.getncattr('f0'))
        theta0=read(ds,'gamma',0)**2
        buoy,level=buoyancy_level(theta0,x,y,markers,level)
        contours={'left_end':ellipse(-1.5,0,.65,.75,markers),
                  'right_end':ellipse(1.5,0,.65,.75,markers),
                  'centre':ellipse(0,0,.8,.6,markers),
                  'full_filament':ellipse(0,0,2.2,1.,markers),
                  'buoyancy_level_control':buoy}
        for name,pts in contours.items():
            if signed_area(pts)<=0:raise ValueError(f'{name}: invalid orientation')
            if np.any((pts[:,0]<x[0])|(pts[:,0]>x[-1])|(pts[:,1]<y[0])|(pts[:,1]>y[-1])):
                raise ValueError(f'{name} is outside scalar-centre interpolation range')
        keys=('J_half','positive','negative','Fq','Rq')
        names=list(contours)+['outer_boundary_control']
        initial={};prior={};acc={name:{key:0. for key in keys} for name in names}
        tracks={name:[pts.copy()] for name,pts in contours.items()}
        rows=[];old=reconstruct(ds,0,p,dx,dy);u0=old['u'];v0=old['v']
        domain_area=(xu[-1]-xu[0])*(yv[-1]-yv[0])
        for k,time in enumerate(t):
            current=old if k==0 else reconstruct(ds,k,p,dx,dy)
            if k:
                u1=current['u'];v1=current['v']
                for name,pts in contours.items():
                    contours[name]=advance(pts,u0,v0,u1,v1,xu,y,x,yv,float(t[k]-t[k-1]),substeps)
                    tracks[name].append(contours[name].copy())
                u0,v0=u1,v1
            J=current['J']
            Fq=current['D']*current['material']
            terms={'J_half':.5*J,'positive':.5*np.maximum(J,0),
                   'negative':.5*np.minimum(J,0),'Fq':Fq,'Rq':Fq-.5*J}
            for name,pts in contours.items():
                G=circulation(pts,u0,v0,xu,y,x,yv,eps,f0)
                instant=integrate_polygon(pts,terms,x,y,dx,dy,quadrature)
                if k==0:initial[name]=G
                else:
                    for key in keys:acc[name][key]+=.5*(prior[name][key]+instant[key])*(t[k]-t[k-1])
                prior[name]=instant
                row=make_row(time,name,signed_area(pts),G,initial[name],instant,acc[name])
                if name=='buoyancy_level_control':
                    theta=current['theta']
                    row['buoyancy_level_error_rms']=float(np.sqrt(np.mean((interpolate(theta,x,y,pts)-level)**2)))
                rows.append(row)
            # The impermeable outer wall is a fixed material contour.
            # Integrate absolute vorticity rather than extrapolating tangential
            # velocities from scalar centres to the wall.
            zeta=current['zeta']
            G=float(f0*domain_area+eps*np.sum(zeta)*dx*dy)
            instant={key:float(np.sum(f)*dx*dy) for key,f in terms.items()}
            name='outer_boundary_control'
            if k==0:initial[name]=G
            else:
                for key in keys:acc[name][key]+=.5*(prior[name][key]+instant[key])*(t[k]-t[k-1])
            prior[name]=instant
            rows.append(make_row(time,name,domain_area,G,initial[name],instant,acc[name]))
            old=current
    out=prefix.with_name(prefix.name+'_budget.csv')
    with out.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])+['buoyancy_level_error_rms'])
        # fieldnames need to be unique
        names=list(dict.fromkeys(writer.fieldnames));writer=csv.DictWriter(f,fieldnames=names)
        writer.writeheader();writer.writerows(rows)
    fig,ax=plt.subplots(figsize=(8,7))
    for name,states in tracks.items():
        for k in sorted(set((0,len(states)//2,len(states)-1))):
            p=states[k];ax.plot(np.r_[p[:,0],p[0,0]],np.r_[p[:,1],p[0,1]],label=f'{name} t={t[k]:g}')
    ax.plot([xu[0],xu[-1],xu[-1],xu[0],xu[0]],
            [yv[0],yv[0],yv[-1],yv[-1],yv[0]],'k--',label='outer boundary')
    ax.set_aspect('equal');ax.legend(fontsize=6,ncol=2);ax.set_xlabel('x');ax.set_ylabel('y')
    fig.tight_layout();fig.savefig(prefix.with_name(prefix.name+'_contours.png'),dpi=160);plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(10,8),sharex=True)
    for name in list(contours)+['outer_boundary_control']:
        subset=[r for r in rows if r['contour']==name]
        axes[0].plot(t,[r['delta_circulation'] for r in subset],label=name)
        axes[0].plot(t,[r['accumulated_forcing'] for r in subset],ls='--',alpha=.6)
        axes[0].plot(t,[r['accumulated_rhs_pv_generation'] for r in subset],ls=':',alpha=.6)
        axes[1].plot(t,[r['kelvin_residual'] for r in subset],label=name)
    axes[0].set_ylabel('Circulation change (solid), forcing (dashed)')
    axes[1].set_ylabel('Kelvin residual');axes[1].set_xlabel('Time')
    axes[1].legend(fontsize=7,ncol=2)
    fig.tight_layout();fig.savefig(prefix.with_name(prefix.name+'_budget.png'),dpi=160);plt.close(fig)
    return out


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',required=True)
    ap.add_argument('--output-prefix',default='S0_B1_kelvin')
    ap.add_argument('--markers',type=int,default=128)
    ap.add_argument('--substeps',type=int,default=4)
    ap.add_argument('--buoyancy-level',type=float)
    ap.add_argument('--quadrature',type=int,default=2)
    a=ap.parse_args()
    if a.markers<16 or a.substeps<1:ap.error('Require --markers >= 16 and --substeps >= 1')
    print('Created',run(a.input,a.output_prefix,a.markers,a.substeps,a.buoyancy_level,a.quadrature))

if __name__=='__main__':main()
