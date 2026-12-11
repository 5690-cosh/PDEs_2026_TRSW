"""RHS-based PV budget from existing bounded TRSW NetCDF snapshots.

Run from the TRSW project directory, with the SAME trsw_rk4.py and
solid_wall_operators.py versions used to produce the NetCDF file:

 python analyse_pv_budget_rhs.py --input experiments/S0_B1/nx256_dt0p0025_save010/trsw_S0_B1.nc --output S0_B1_rhs_budget.csv --plot S0_B1_rhs_budget.png

This is a postprocessor: no integration and no modification of the source NC.
It computes q_t from the instantaneous solver RHS, not from saved-time
finite differences. Saved-time residuals are compared if present.
"""
from __future__ import annotations
import argparse
import csv
from contextlib import contextmanager
from pathlib import Path
import numpy as np
from netCDF4 import Dataset
import parameters as p
import solid_wall_operators as op
import trsw_rk4 as solver


def read(ds, name, index=None, dimensions=None):
    if name not in ds.variables:
        raise ValueError(f'Missing required NetCDF variable: {name}')
    var = ds.variables[name]
    if dimensions is not None and var.dimensions != dimensions:
        raise ValueError(f'{name} dimensions {var.dimensions}, expected {dimensions}')
    data = np.ma.asarray(var[:] if index is None else var[index])
    if np.any(np.ma.getmaskarray(data)):
        raise ValueError(f'Masked data in {name}')
    arr = np.asarray(data, dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f'Nonfinite values in {name}')
    return arr


@contextmanager
def dataset_parameters(ds):
    """Temporarily use the saved model coefficients, restore on exit."""
    attrs = ('nx','ny','dx','dy','D_ref','epsilon','f0','C_theta','C_gamma')
    missing = [a for a in attrs if a not in ds.ncattrs()]
    if missing:
        raise ValueError(f'Missing model metadata {missing}; cannot safely evaluate solver RHS')
    old = {a:getattr(p,a) for a in attrs}
    try:
        for a in attrs:
            setattr(p,a,ds.getncattr(a))
        p.nx=int(p.nx);p.ny=int(p.ny)
        for a in attrs[2:]:
            setattr(p,a,float(getattr(p,a)))
        yield
    finally:
        for a,v in old.items():
            setattr(p,a,v)


def rms(a, mask=None):
    vals=a if mask is None else a[mask]
    return float(np.sqrt(np.mean(vals**2)))


def masks(ny,nx,boundary_cells,central_fraction):
    if not (1 <= boundary_cells < min(nx,ny)/2):
        raise ValueError('boundary-cells must be positive and less than half the grid')
    if not 0 < central_fraction < .5:
        raise ValueError('central-fraction must be in (0,0.5)')
    y,x=np.indices((ny,nx))
    edge=(x<boundary_cells)|(x>=nx-boundary_cells)|(y<boundary_cells)|(y>=ny-boundary_cells)
    central=(abs((x+.5)/nx-.5)<=central_fraction)&(abs((y+.5)/ny-.5)<=central_fraction)&~edge
    return {'full_domain':np.ones((ny,nx),bool),'boundary':edge,
            'central_proxy':central,'other_interior':~(edge|central)}


def budget(u,v,xi,gamma,dx,dy):
    """Compute one RHS budget in internal (x,y) order."""
    D=p.D_ref+xi
    if np.any(D<=0):
        raise ValueError('Nonpositive thickness')
    if np.max(np.abs(u[[0,-1],:]))>1e-12 or np.max(np.abs(v[:,[0,-1]]))>1e-12:
        raise ValueError('Saved wall-normal velocity is not zero')
    du,dv,dxi,_=solver.solve(u,v,xi,gamma)
    zeta=op.relative_vorticity(u,v,dx,dy)
    zeta_t=op.relative_vorticity(du,dv,dx,dy)
    q=(p.f0+p.epsilon*zeta)/D
    qt=p.epsilon*zeta_t/D-(p.f0+p.epsilon*zeta)*dxi/D**2
    adv=op.material_advection(q,u,v,dx,dy,trace=None)
    theta=gamma**2
    J=op.signed_jacobian(D,theta,dx,dy,p.C_theta)
    source=op.pv_source(J,D)
    material=qt+adv
    return {'q_t_rhs':qt,'pv_advection':adv,'material_pv_tendency_rhs':material,
            'pv_source_rhs':source,'pv_budget_residual_rhs':material-source}


def analyse(input_path,output_path,plot_path=None,boundary_cells=4,central_fraction=.3,
            relative_floor=1e-12,absolute_floor=0.,snapshot_time=None,snapshot_output=None):
    if relative_floor<0 or absolute_floor<0:
        raise ValueError('Thresholds must be nonnegative')
    input_path=Path(input_path)
    rows=[]
    with Dataset(input_path,'r') as ds, dataset_parameters(ds):
        t=read(ds,'time',dimensions=('time',))
        if len(t)<1 or np.any(np.diff(t)<=0):
            raise ValueError('Invalid time coordinate')
        nx,ny=p.nx,p.ny
        region_masks=masks(ny,nx,boundary_cells,central_fraction)
        stored_names=('pv_budget_residual','pv_source','material_pv_tendency')
        has_saved=all(n in ds.variables for n in stored_names)
        snapshots=[]
        for k,time in enumerate(t):
            # NetCDF is (time,y,x), while solver arrays use (x,y).
            u=read(ds,'u',k,('time','y','x_u')).T
            v=read(ds,'v',k,('time','y_v','x')).T
            xi=read(ds,'xi',k,('time','y','x')).T
            gamma=read(ds,'gamma',k,('time','y','x')).T
            if (u.shape!=(nx+1,ny) or v.shape!=(nx,ny+1) or
                xi.shape!=(nx,ny) or gamma.shape!=(nx,ny)):
                raise ValueError('NetCDF grid shape inconsistent with saved metadata')
            result=budget(u,v,xi,gamma,p.dx,p.dy)
            # Stored saved-time diagnostic fields, not recomputed from RHS.
            saved={n:read(ds,n,k,('time','y','x')).T for n in stored_names} if has_saved else None
            for region,mask_yx in region_masks.items():
                if not np.any(mask_yx):
                    continue
                mask=mask_yx.T
                source=rms(result['pv_source_rhs'],mask)
                res=rms(result['pv_budget_residual_rhs'],mask)
                material=rms(result['material_pv_tendency_rhs'],mask)
                saved_res=rms(saved['pv_budget_residual'],mask) if saved else np.nan
                saved_source=rms(saved['pv_source'],mask) if saved else np.nan
                delta=rms(saved['pv_budget_residual']-result['pv_budget_residual_rhs'],mask) if saved else np.nan
                rows.append(dict(time=float(time),region=region,n_cells=int(mask.sum()),
                                 source_rms=source,material_rhs_rms=material,rhs_residual_rms=res,
                                 saved_source_rms=saved_source,saved_residual_rms=saved_res,
                                 saved_minus_rhs_residual_rms=delta))
            if snapshot_time is not None and k==int(np.argmin(abs(t-snapshot_time))):
                snapshots.append((float(time),result,saved))
        # Use a global source scale, consistently across regions and times,
        # so a small local denominator does not produce misleading ratios.
        source_max=max(r['source_rms'] for r in rows if r['region']=='full_domain')
        floor=max(absolute_floor,relative_floor*source_max)
        for row in rows:
            den=row['source_rms']
            row['source_threshold']=floor
            row['normalized_rhs_residual']=(row['rhs_residual_rms']/den if den>floor else '')
            row['normalized_saved_residual']=(row['saved_residual_rms']/den
                if den>floor and np.isfinite(row['saved_residual_rms']) else '')
        output_path=Path(output_path);output_path.parent.mkdir(parents=True,exist_ok=True)
        with output_path.open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        if snapshots and snapshot_output:
            time,result,saved=snapshots[0]
            payload={**result,'time':np.array(time)}
            if saved:
                payload.update({'saved_'+k:v for k,v in saved.items()})
            np.savez_compressed(snapshot_output,**payload)
    if plot_path:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        data=[r for r in rows if r['region']=='full_domain']
        fig,ax=plt.subplots(2,1,figsize=(10,8),sharex=True,constrained_layout=True)
        time=[r['time'] for r in data]
        for key,label in [('source_rms','PV source'),('material_rhs_rms','Material tendency (RHS)'),
                          ('rhs_residual_rms','RHS residual'),('saved_residual_rms','Saved-time residual')]:
            ax[0].plot(time,[r[key] for r in data],label=label)
        ax[0].set_ylabel('Domain RMS');ax[0].legend();ax[0].grid(alpha=.25)
        for key,label in [('normalized_rhs_residual','RHS/source'),
                          ('normalized_saved_residual','Saved/source')]:
            ax[1].plot(time,[float(r[key]) if r[key]!='' else np.nan for r in data],label=label)
        ax[1].set_ylabel('Normalized residual');ax[1].set_xlabel('Time')
        ax[1].legend();ax[1].grid(alpha=.25)
        fig.suptitle('TRSW instantaneous RHS versus saved-time PV budget')
        Path(plot_path).parent.mkdir(parents=True,exist_ok=True)
        fig.savefig(plot_path,dpi=170);plt.close(fig)
    return len(t),output_path


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',required=True)
    ap.add_argument('--output',default='pv_budget_rhs.csv')
    ap.add_argument('--plot',help='Optional PNG time-series comparison')
    ap.add_argument('--boundary-cells',type=int,default=4)
    ap.add_argument('--central-fraction',type=float,default=.3)
    ap.add_argument('--relative-floor',type=float,default=1e-12)
    ap.add_argument('--absolute-floor',type=float,default=0.)
    ap.add_argument('--snapshot-time',type=float,help='Optional time for spatial NPZ snapshot')
    ap.add_argument('--snapshot-output',help='Output .npz path for selected spatial fields')
    args=ap.parse_args()
    try:
        n,out=analyse(args.input,args.output,args.plot,args.boundary_cells,
                      args.central_fraction,args.relative_floor,args.absolute_floor,
                      args.snapshot_time,args.snapshot_output)
    except (OSError,ValueError,FloatingPointError) as exc:
        ap.exit(2,f'PV budget RHS analysis failed: {exc}\n')
    print(f'Processed {n} saved states. CSV: {out}')

if __name__=='__main__':
    main()
