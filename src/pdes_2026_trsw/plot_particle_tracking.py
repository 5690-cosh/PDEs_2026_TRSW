"""Static Lagrangian particle tracking for bounded C-grid TRSW NetCDF outputs.

Works with full and prognostic-only files containing u, v, gamma and time.
Particles are passive markers, not a thermal diffusion or mixing model.

Example:
 python plot_particle_tracking.py --input experiments/S0_B1/nx256_dt0p00125_save020/trsw_S0_B1.nc --times 0 5 10 15 20 --particles 5000 --seed 42 --mode all --output-prefix S0_B1_particles

Outputs (depending on --mode): *_positions.png, *_trajectories.png,
*_statistics.png, *_statistics.csv. No animation is produced.
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from netCDF4 import Dataset

COLORS = {'cold': '#2674bd', 'front': '#8b5cb8', 'warm': '#e58a34'}


def get_var(ds, name, index=None, dims=None):
    if name not in ds.variables:
        raise ValueError(f'Missing NetCDF variable: {name}')
    v = ds.variables[name]
    if dims is not None and tuple(v.dimensions) != tuple(dims):
        raise ValueError(f'{name}: expected dimensions {dims}, got {v.dimensions}')
    a = np.ma.asarray(v[:] if index is None else v[index])
    if np.any(np.ma.getmaskarray(a)):
        raise ValueError(f'{name} contains masked data')
    a = np.asarray(a, dtype=float)
    if not np.all(np.isfinite(a)):
        raise ValueError(f'{name} contains nonfinite data')
    return a


def bilinear(field, xs, ys, points, *, scalar_boundary=False):
    """Vectorized interpolation on a nonperiodic regular grid, (x,y) data."""
    px, py = points[:, 0], points[:, 1]
    if scalar_boundary:
        # Scalar centres stop half a cell before the physical walls.
        # Evaluate boundary-near particles at the nearest scalar centre,
        # without changing their actual Lagrangian positions.
        px = np.clip(px, xs[0], xs[-1])
        py = np.clip(py, ys[0], ys[-1])
    if np.any((px < xs[0]) | (px > xs[-1]) | (py < ys[0]) | (py > ys[-1])):
        raise ValueError('Particle outside interpolation range; reduce time step or inspect wall handling')
    i = np.clip(np.searchsorted(xs, px, side='right')-1, 0, len(xs)-2)
    j = np.clip(np.searchsorted(ys, py, side='right')-1, 0, len(ys)-2)
    ax = (px-xs[i])/(xs[i+1]-xs[i]); ay = (py-ys[j])/(ys[j+1]-ys[j])
    return ((1-ax)*(1-ay)*field[i,j] + ax*(1-ay)*field[i+1,j]
            + (1-ax)*ay*field[i,j+1] + ax*ay*field[i+1,j+1])


def face_velocity(u, v, x, y, xu, yv, pts):
    # Interpolate native face fields; extend tangential velocities to walls
    # using the nearest centre value, while normal face velocities remain zero.
    # Particles are kept in the physical domain, not clipped to scalar centres.
    uc = bilinear(u, xu, y, np.column_stack((pts[:,0],np.clip(pts[:,1],y[0],y[-1]))))
    vc = bilinear(v, x, yv, np.column_stack((np.clip(pts[:,0],x[0],x[-1]),pts[:,1])))
    return np.column_stack((uc,vc))


def advance(pts, u0, v0, u1, v1, x, y, xu, yv, dt, substeps):
    """RK4 marker trajectories with linearly interpolated saved velocities."""
    h = dt/substeps
    pos = pts.copy()
    xmin,xmax=xu[0],xu[-1];ymin,ymax=yv[0],yv[-1]
    def vel(q, a):
        # Roundoff-only wall correction, never silently clip real crossings.
        if np.any((q[:,0]<xmin-1e-9)|(q[:,0]>xmax+1e-9)|
                  (q[:,1]<ymin-1e-9)|(q[:,1]>ymax+1e-9)):
            raise ValueError('Particle crossed impermeable wall; check temporal resolution')
        z=q.copy();z[:,0]=np.clip(z[:,0],xmin,xmax);z[:,1]=np.clip(z[:,1],ymin,ymax)
        return face_velocity((1-a)*u0+a*u1,(1-a)*v0+a*v1,x,y,xu,yv,z)
    for k in range(substeps):
        a=k/substeps
        k1=vel(pos,a)
        k2=vel(pos+.5*h*k1,a+.5/substeps)
        k3=vel(pos+.5*h*k2,a+.5/substeps)
        k4=vel(pos+h*k3,a+1/substeps)
        pos+=h*(k1+2*k2+2*k3+k4)/6
    return pos


def seed_particles(x, y, xu, yv, theta, count, seed, front_fraction):
    """Seed uniform-area markers; classify by fixed buoyancy contrast fractions."""
    rng=np.random.default_rng(seed)
    # Keep a half-cell buffer so scalar interpolation is well defined.
    pts=np.column_stack((rng.uniform(x[0],x[-1],count),
                         rng.uniform(y[0],y[-1],count)))
    th0=bilinear(theta,x,y,pts)
    low=float(np.min(theta)); high=float(np.max(theta))
    if high-low < 1e-12:
        raise ValueError('Initial buoyancy is uniform: no cold/warm origin classes')
    # Cold, front, warm classification uses fixed physical fractions of
    # initial anomaly contrast, not sample quantiles.
    z=(th0-low)/(high-low)
    classes=np.full(count,'front',dtype='<U5')
    classes[z<front_fraction]='cold'
    classes[z>1-front_fraction]='warm'
    return pts,th0,classes


def save_figure(fig,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=180,bbox_inches='tight')
    plt.close(fig)


def analyse(path, output_prefix, times=(0,5,10,15,20), particles=5000,
            seed=42, substeps=4, mode='all', front_fraction=.25,
            trajectory_count=100, bins=12):
    if particles<3 or substeps<1 or trajectory_count<1 or bins<2:
        raise ValueError('Invalid particle count, substeps, trajectory count or bins')
    if not 0<front_fraction<.5:
        raise ValueError('front-fraction must be between zero and 0.5')
    output_prefix=Path(output_prefix)
    with Dataset(path) as ds:
        t=get_var(ds,'time',dims=('time',))
        x=get_var(ds,'x',dims=('x',));y=get_var(ds,'y',dims=('y',))
        xu=get_var(ds,'x_u',dims=('x_u',));yv=get_var(ds,'y_v',dims=('y_v',))
        if t.size<2 or np.any(np.diff(t)<=0):raise ValueError('Time coordinate must increase')
        if any(np.any(np.diff(a)<=0) for a in (x,y,xu,yv)):
            raise ValueError('Grid coordinates must increase')
        requested=np.asarray(times,dtype=float)
        if not np.all(np.isfinite(requested)) or np.any(requested<t[0]) or np.any(requested>t[-1]):
            raise ValueError('Requested snapshot times must be within saved time range')
        indexes=np.unique([int(np.argmin(abs(t-z))) for z in requested])
        last=int(max(indexes))
        if 'gamma' in ds.variables:
            def theta_at(k):return get_var(ds,'gamma',k,('time','y','x')).T**2
        else:
            def theta_at(k):return get_var(ds,'theta',k,('time','y','x')).T
        theta0=theta_at(0)
        start,initial_theta,classes=seed_particles(x,y,xu,yv,theta0,particles,seed,front_fraction)
        pos=start.copy()
        selected=np.random.default_rng(seed+1).choice(particles,size=min(trajectory_count,particles),replace=False)
        tracks=[]
        snapshots={0:pos.copy()}
        records=[]
        u0=get_var(ds,'u',0,('time','y','x_u')).T
        v0=get_var(ds,'v',0,('time','y_v','x')).T
        for k in range(last+1):
            if k:
                u1=get_var(ds,'u',k,('time','y','x_u')).T
                v1=get_var(ds,'v',k,('time','y_v','x')).T
                pos=advance(pos,u0,v0,u1,v1,x,y,xu,yv,float(t[k]-t[k-1]),substeps)
                u0,v0=u1,v1
            if k in indexes:snapshots[k]=pos.copy()
            if mode in ('all','trajectories'):tracks.append(pos[selected].copy())
            if mode in ('all','statistics'):
                theta_now=theta_at(k)
                tracer_error=bilinear(theta_now,x,y,pos,scalar_boundary=True)-initial_theta
                displacement=np.sum((pos-start)**2,axis=1)
                # Crossings are relative to *initial* cold/warm footprint,
                # not irreversible molecular mixing.
                z_now=(bilinear(theta0,x,y,pos,scalar_boundary=True)-np.min(theta0))/(np.max(theta0)-np.min(theta0))
                cold_origin=(classes=='cold');warm_origin=(classes=='warm')
                # A spatial-bin origin interleaving index: 0 for pure bins,
                # max 1 for equal cold and warm counts (front markers excluded).
                H,_,_=np.histogram2d(pos[cold_origin,0],pos[cold_origin,1],bins=bins,
                                      range=((xu[0],xu[-1]),(yv[0],yv[-1])))
                W,_,_=np.histogram2d(pos[warm_origin,0],pos[warm_origin,1],bins=bins,
                                      range=((xu[0],xu[-1]),(yv[0],yv[-1])))
                total=H+W
                interleave=float(np.sum(np.where(total>0,2*np.minimum(H,W),0))/max(total.sum(),1))
                records.append(dict(time=float(t[k]),mean_square_displacement=float(displacement.mean()),
                    cold_origin_outside_initial_cold_fraction=float(np.mean(z_now[cold_origin]>=front_fraction)) if cold_origin.any() else np.nan,
                    warm_origin_inside_initial_cold_fraction=float(np.mean(z_now[warm_origin]<front_fraction)) if warm_origin.any() else np.nan,
                    origin_interleaving_index=interleave,
                    buoyancy_error_rms=float(np.sqrt(np.mean(tracer_error**2))),
                    buoyancy_error_max=float(np.max(abs(tracer_error)))))
        # Make plots only after all tracking completes successfully.
        if mode in ('all','positions'):
            cols=min(3,len(indexes));rows=int(np.ceil(len(indexes)/cols))
            fig,axs=plt.subplots(rows,cols,figsize=(5*cols,4.6*rows),squeeze=False,sharex=True,sharey=True)
            for ax,k in zip(axs.flat,indexes):
                for name in ('warm','front','cold'):
                    mask=classes==name
                    ax.scatter(snapshots[k][mask,0],snapshots[k][mask,1],s=2.0,c=COLORS[name],
                               alpha=.6,rasterized=True,label=name)
                ax.set_title(f't = {t[k]:g}');ax.set_aspect('equal');ax.set_xlim(xu[0],xu[-1]);ax.set_ylim(yv[0],yv[-1])
                ax.set_xlabel('x');ax.set_ylabel('y')
            for ax in list(axs.flat)[len(indexes):]:ax.set_visible(False)
            axs.flat[0].legend(markerscale=3,loc='best')
            fig.suptitle('Lagrangian markers coloured by initial buoyancy region',y=1.02)
            fig.tight_layout(rect=[0,0,1,.95])
            save_figure(fig,output_prefix.with_name(output_prefix.name+'_positions.png'))
        if mode in ('all','trajectories'):
            fig,ax=plt.subplots(figsize=(8,7))
            trajectories=np.stack(tracks)
            for j,i in enumerate(selected):
                ax.plot(trajectories[:,j,0],trajectories[:,j,1],c=COLORS[classes[i]],lw=.65,alpha=.55)
            for name in ('cold','front','warm'):
                ax.plot([],[],c=COLORS[name],label=name)
            ax.set_xlim(xu[0],xu[-1]);ax.set_ylim(yv[0],yv[-1]);ax.set_aspect('equal')
            ax.set_xlabel('x');ax.set_ylabel('y');ax.legend()
            ax.set_title(f'Trajectories of {len(selected)} passive markers, t = {t[0]:g} to {t[last]:g}')
            save_figure(fig,output_prefix.with_name(output_prefix.name+'_trajectories.png'))
        if mode in ('all','statistics'):
            csvpath=output_prefix.with_name(output_prefix.name+'_statistics.csv')
            csvpath.parent.mkdir(parents=True,exist_ok=True)
            with csvpath.open('w',newline='',encoding='utf-8') as f:
                writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
            fig,axs=plt.subplots(2,2,figsize=(11,8),sharex=True,constrained_layout=True)
            def plot(ax,key,title):
                ax.plot([r['time'] for r in records],[r[key] for r in records]);ax.set_title(title);ax.grid(alpha=.25)
            plot(axs[0,0],'mean_square_displacement','Mean-square displacement')
            plot(axs[0,1],'origin_interleaving_index','Origin interleaving (bin dependent)')
            plot(axs[1,0],'cold_origin_outside_initial_cold_fraction','Cold-origin outside initial cold footprint')
            plot(axs[1,1],'buoyancy_error_rms','Parcel buoyancy conservation error (RMS)')
            for ax in axs[1]:ax.set_xlabel('Time')
            fig.suptitle('Stirring and trajectory-consistency diagnostics')
            save_figure(fig,output_prefix.with_name(output_prefix.name+'_statistics.png'))
    return {'snapshots':len(indexes),'particles':particles,'final_time':float(t[last])}


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input',required=True)
    parser.add_argument('--times',type=float,nargs='+',default=[0,5,10,15,20])
    parser.add_argument('--particles',type=int,default=5000)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--substeps',type=int,default=4)
    parser.add_argument('--mode',choices=('all','positions','trajectories','statistics'),default='all')
    parser.add_argument('--output-prefix',default='particle_tracking')
    parser.add_argument('--front-fraction',type=float,default=.25)
    parser.add_argument('--trajectory-count',type=int,default=100)
    parser.add_argument('--bins',type=int,default=12)
    a=parser.parse_args()
    try:
        result=analyse(a.input,a.output_prefix,a.times,a.particles,a.seed,a.substeps,
                       a.mode,a.front_fraction,a.trajectory_count,a.bins)
    except (OSError,ValueError) as exc:
        parser.exit(2,f'Particle tracking failed: {exc}\n')
    print('Completed:',result)

if __name__=='__main__':main()
