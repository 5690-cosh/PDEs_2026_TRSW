"""TRSW depth-buoyancy gradient decomposition for full/prognostic NetCDF.

Run:
 python analyse_gradient_misalignment.py --input experiments/S0_B1/run.nc --output-prefix S0_B1_misalignment

Requires solid_wall_operators.py alongside this script for exactly the
bounded gradient stencils used in the TRSW diagnostics. The input must
contain D/xi and theta/gamma, or saved gradient components. For
prognostic-only files C_theta and D_ref must be in NetCDF attributes.
"""
import argparse
import csv
from pathlib import Path
import numpy as np
from netCDF4 import Dataset
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def _read(ds, name, k=None):
    if name not in ds.variables:
        raise ValueError('Missing NetCDF variable: '+name)
    var=ds.variables[name]
    data=np.ma.asarray(var[:] if k is None else var[k])
    if np.any(np.ma.getmaskarray(data)):
        raise ValueError('Masked values in '+name)
    a=np.asarray(data,dtype=float)
    if not np.all(np.isfinite(a)):
        raise ValueError('Nonfinite values in '+name)
    return a


def _field(ds,name,k):
    if ds.variables[name].dimensions!=('time','y','x'):
        raise ValueError(name+' must have dimensions (time,y,x)')
    return _read(ds,name,k).T


def _rms(a):
    return float(np.sqrt(np.mean(a*a)))


def metrics(Dx,Dy,Tx,Ty,D,relative_threshold=1e-8):
    """Compute independent strength, orientation, Jacobian and PV metrics.

    M = ||J||_2/||G||_2, where G=|grad D||grad theta|.
    Norms use the same uniform-grid area weighting (cancels in M).
    Undefined M is NaN if G vanishes. Angle masking is separate.
    """
    arrays=[np.asarray(a,dtype=float) for a in (Dx,Dy,Tx,Ty,D)]
    if len({a.shape for a in arrays})!=1 or arrays[0].ndim!=2:
        raise ValueError('All inputs must be same-shape 2D scalar fields')
    if not all(np.all(np.isfinite(a)) for a in arrays):
        raise ValueError('Nonfinite fields')
    Dx,Dy,Tx,Ty,D=arrays
    if np.any(D<=0):raise ValueError('Nonpositive thickness')
    if relative_threshold<0 or not np.isfinite(relative_threshold):
        raise ValueError('Invalid relative threshold')
    gd=np.hypot(Dx,Dy);gt=np.hypot(Tx,Ty)
    G=gd*gt
    J=Dx*Ty-Dy*Tx
    source=J/(2*D)
    G_rms=_rms(G);J_rms=_rms(J)
    M=J_rms/G_rms if G_rms>0 else np.nan
    # Both gradients must be significant relative to their respective maxima.
    mask=(gd>relative_threshold*np.max(gd))&(gt>relative_threshold*np.max(gt))&(G>0)
    signed_angle=np.full(D.shape,np.nan)
    sine=np.full(D.shape,np.nan)
    signed_angle[mask]=np.arctan2(J[mask],Dx[mask]*Tx[mask]+Dy[mask]*Ty[mask])
    sine[mask]=J[mask]/G[mask]
    # Signed source contributions retain cancellation information.
    plus=float(np.mean(np.maximum(J,0)))
    minus=float(np.mean(np.minimum(J,0)))
    return dict(gradient_product_rms=G_rms,jacobian_rms=J_rms,
        weighted_misalignment=M,pv_source_rms=_rms(source),
        grad_D_rms=_rms(gd),grad_theta_rms=_rms(gt),
        jacobian_positive_mean=plus,jacobian_negative_mean=minus,
        jacobian_signed_mean=float(np.mean(J)),
        valid_angle_fraction=float(np.mean(mask)),
        G=G,J=J,source=source,signed_angle=signed_angle,sine=sine)


def run(input_path,output_prefix,relative_threshold=1e-8,snapshot_times=(5,10,15,20)):
    from solid_wall_operators import scalar_gradient,scalar_gradient_with_trace
    prefix=Path(output_prefix);prefix.parent.mkdir(parents=True,exist_ok=True)
    with Dataset(input_path) as ds:
        t=_read(ds,'time')
        x=_read(ds,'x');y=_read(ds,'y')
        if t.ndim!=1 or len(t)<1 or np.any(np.diff(t)<=0):
            raise ValueError('Invalid time coordinate')
        dx=float(np.diff(x).mean());dy=float(np.diff(y).mean())
        if dx<=0 or dy<=0:raise ValueError('Invalid spatial coordinates')
        saved=all(name in ds.variables for name in ('D_x','D_y','theta_x','theta_y'))
        if not saved and ('D_ref' not in ds.ncattrs() or 'C_theta' not in ds.ncattrs()):
            raise ValueError('Prognostic-only input requires D_ref and C_theta metadata')
        rows=[];snapshots={}
        picks={int(np.argmin(abs(t-s))):float(t[int(np.argmin(abs(t-s)))])
               for s in snapshot_times if t[0]<=s<=t[-1]}
        for k,time in enumerate(t):
            if 'D' in ds.variables:D=_field(ds,'D',k)
            else:D=float(ds.getncattr('D_ref'))+_field(ds,'xi',k)
            if saved:
                Dx,Dy,Tx,Ty=(_field(ds,name,k) for name in ('D_x','D_y','theta_x','theta_y'))
            else:
                theta=(_field(ds,'theta',k) if 'theta' in ds.variables
                       else _field(ds,'gamma',k)**2)
                Dx,Dy=scalar_gradient(D,dx,dy)
                Tx,Ty=scalar_gradient_with_trace(theta,dx,dy,float(ds.getncattr('C_theta')))
            m=metrics(Dx,Dy,Tx,Ty,D,relative_threshold)
            rows.append({'time':float(time),**{name:value for name,value in m.items()
                                              if np.isscalar(value)}})
            if k in picks:snapshots[k]=(picks[k],m)
    csvpath=prefix.with_name(prefix.name+'_timeseries.csv')
    with csvpath.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    fig,axs=plt.subplots(3,1,figsize=(10,10),sharex=True,constrained_layout=True)
    for name,label in [('gradient_product_rms','Gradient product RMS'),('jacobian_rms','Signed Jacobian RMS')]:
        axs[0].plot(t,[r[name] for r in rows],label=label)
    axs[0].legend();axs[0].set_ylabel('Gradient interaction')
    axs[1].plot(t,[r['weighted_misalignment'] for r in rows],label='M = ||J|| / ||G||')
    axs[1].set_ylabel('Weighted misalignment');axs[1].set_ylim(-.02,1.02)
    axs[2].plot(t,[r['pv_source_rms'] for r in rows],label='PV-source RMS')
    axs[2].set_ylabel('PV-source RMS');axs[2].set_xlabel('Time')
    for ax in axs:ax.grid(alpha=.25);ax.legend()
    fig.suptitle('TRSW gradient-strength and misalignment decomposition')
    fig.savefig(prefix.with_name(prefix.name+'_timeseries.png'),dpi=170);plt.close(fig)
    if snapshots:
        fig,axs=plt.subplots(len(snapshots),3,figsize=(12,3.5*len(snapshots)),squeeze=False,constrained_layout=True)
        for row,(k,(time,m)) in enumerate(sorted(snapshots.items())):
            for col,(name,label) in enumerate([('G','|grad D| |grad theta|'),('signed_angle','Signed angle (rad)'),('J','Signed Jacobian')]):
                arr=m[name].T
                if not np.any(np.isfinite(arr)):
                    axs[row,col].text(.5,.5,'Undefined',ha='center',va='center',transform=axs[row,col].transAxes)
                else:
                    im=axs[row,col].imshow(arr,origin='lower',extent=(x[0],x[-1],y[0],y[-1]),aspect='auto',cmap='coolwarm' if col else 'viridis')
                    fig.colorbar(im,ax=axs[row,col],shrink=.8)
                axs[row,col].set_title(f'{label}, t={time:g}')
        fig.savefig(prefix.with_name(prefix.name+'_snapshots.png'),dpi=160);plt.close(fig)
    return csvpath


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',required=True)
    ap.add_argument('--output-prefix',default='gradient_misalignment')
    ap.add_argument('--relative-threshold',type=float,default=1e-8)
    ap.add_argument('--times',nargs='+',type=float,default=[5,10,15,20])
    args=ap.parse_args()
    print('Created',run(args.input,args.output_prefix,args.relative_threshold,args.times))

if __name__=='__main__':main()
