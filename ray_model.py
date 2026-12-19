#!/usr/bin/env python3
"""
Ray model of the confocal fluorescence image of a dyed droplet in a continuous phase of higher refractive index.

  python ray_model.py          quick check: base case with matched immersion and one 10x case; prints R_F/R, H'/2R and V_F/V
  python ray_model.py all      every run behind Tables S2 and S3 of the supplementary material, written to data/model_runs.csv

Needs numpy, scipy and a C compiler (cc). The C routine is compiled on first use into model_cache/.
Lengths are in units of the droplet radius R; z is measured from the droplet centre along the optical axis.
"""
import os, sys, subprocess, ctypes, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.optimize import curve_fit
from scipy.special import erf

# ------------------------------------------------------------------ parameters to adjust
N_DROP = 1.333            # refractive index of the droplet (water)
N_OIL = 1.51              # refractive index of the continuous phase (30 % phenyl silicone oil)
SIN_O = 0.30              # base case: sine of the aperture half-angle in the oil
A_OVER_R = 0.014          # base case: pinhole radius referred to the object / droplet radius
M_RAYS = 50000            # rays per bundle and focus position
N_THREADS = 4
OBJECTIVES = {'10x': dict(NA=0.45, n_i=1.0, a_um=0.96), '20x': dict(NA=0.75, n_i=1.0, a_um=0.607),
              '40x': dict(NA=1.15, n_i=1.333, a_um=0.75), '100x': dict(NA=1.35, n_i=1.406, a_um=0.338)}
OBJECTIVE_RUNS = [('10x', 50, 1.0), ('10x', 50, 5.0), ('10x', 70, 1.0), ('10x', 70, 5.0), ('10x', 100, 0.5), ('10x', 100, 3.0), ('20x', 52, 3.0),
                  ('40x', 10, 8.0), ('40x', 10, 15.0), ('40x', 16, 5.0), ('40x', 16, 9.0), ('40x', 28, 3.0), ('40x', 28, 5.5),
                  ('100x', 5, 10.0), ('100x', 5, 25.0), ('100x', 7.5, 7.0), ('100x', 7.5, 17.0), ('100x', 11, 5.0), ('100x', 11, 12.0)]   # objective, radius (um), depth of the lower pole (R)
PLANES = [0.15, 0.25, 0.32, 0.38, 0.44, 0.50, 0.56, 0.62, 0.70, 0.80]      # fractions of the apparent height that locate the widest plane
VOLUME_PLANES = [round(0.05*k, 2) for k in range(1, 20)]                    # fractions of the apparent height at which the outline is taken for the volume
# ------------------------------------------------------------------

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, 'model_cache')
M_IDX = N_DROP/N_OIL

C_SRC = r"""#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
typedef struct { double px,py,pz, dx,dy,dz, L, w; } ray_t;
static inline uint64_t rng_next(uint64_t *s){ uint64_t x=*s; x^=x>>12; x^=x<<25; x^=x>>27; *s=x; return x*0x2545F4914F6CDD1DULL; }
static inline double rng_u(uint64_t *s){ return (rng_next(s)>>11)*(1.0/9007199254740992.0); }
/* par: 0 m=n_d/n_o, 1 nio=n_i/n_o, 2 smax=NA/n_i, 3 zc (coverslip plane, R units, centre of droplet at 0), 4 a (pinhole radius, object space),
        5 sig_e, 6 sig_d (Gaussian blur of aim point), 7 M rays per bundle, 8 dz slab, 9 h bin, 10 set to 1 to switch the Fresnel loss off, 11 depth for which the flat-interface aberration is pre-compensated (0 = none; R units) */
static int make_rays(ray_t *R, int M, int kind, double xs, double zN, const double *par, uint64_t *seed, double *stat){
  double m=par[0], nio=par[1], smax=par[2], zc=par[3], a=par[4], sige=par[5], sigd=par[6], dcol=par[11];
  double cmax = sqrt(1-smax*smax); int n=0; double sumT=0;
  for(int i=0;i<M;i++){
    double si, ci;
    if(kind==0){ double u=rng_u(seed)*smax*smax; si=sqrt(u); ci=sqrt(1-u);}       /* excitation: uniformly filled pupil */
    else { ci = 1-(1-cmax)*rng_u(seed); si=sqrt(1-ci*ci);}                         /* detection: uniform in solid angle */
    double ph = 2*M_PI*rng_u(seed), cp=cos(ph), sp=sin(ph);
    double g1 = sqrt(-2*log(1-rng_u(seed))), g2 = 2*M_PI*rng_u(seed);
    double sg = (kind==0)? sige : sigd;
    double ux = sg*g1*cos(g2), uy = sg*g1*sin(g2);
    if(kind==1){ double r=a*sqrt(rng_u(seed)), t=2*M_PI*rng_u(seed); ux+=r*cos(t); uy+=r*sin(t);}    
    double ti = si/ci;
    double so = nio*si; double co = sqrt(1-so*so); double to = so/co;
    /* nominal depth above the coverslip: zN-zc.  ray crosses the coverslip plane at lateral offset -(zN-zc)*ti from the aim point.
       optional collar: the objective is pre-corrected for a nominal depth dcol in the oil, i.e. the lateral offset at the coverslip
       is changed by dcol*(ti - to*nio_parax) so that at depth dcol all zones meet at the paraxial focus.  paraxial ratio to/ti -> nio */
    double off = (zN-zc)*ti;
    if(dcol!=0.0) off += dcol*(to/nio - ti);
    double Cx = xs+ux-off*cp, Cy = uy-off*sp, Cz = zc;
    double dx=so*cp, dy=so*sp, dz=co;
    double b = Cx*dx+Cy*dy+Cz*dz; double c = Cx*Cx+Cy*Cy+Cz*Cz-1; double disc=b*b-c;
    if(disc<=0) continue;
    double s1 = -b-sqrt(disc); if(s1<=0) continue;
    double Px=Cx+s1*dx, Py=Cy+s1*dy, Pz=Cz+s1*dz;
    double cosi = -(dx*Px+dy*Py+dz*Pz); if(cosi<=0) continue;
    double sin2t = (1-cosi*cosi)/(m*m); if(sin2t>=1) continue;
    double cost = sqrt(1-sin2t);
    double rs = (cosi-m*cost)/(cosi+m*cost), rp=(m*cosi-cost)/(m*cosi+cost);
    double T = (par[10]>0.5)? 1.0 : 1-0.5*(rs*rs+rp*rp);
    double e = 1.0/m; double k = e*cosi-cost;
    double qx=e*dx+k*Px, qy=e*dy+k*Py, qz=e*dz+k*Pz;
    double L = -2*(Px*qx+Py*qy+Pz*qz); if(L<=0) continue;
    R[n].px=Px; R[n].py=Py; R[n].pz=Pz; R[n].dx=qx; R[n].dy=qy; R[n].dz=qz; R[n].L=L; R[n].w=T; n++; sumT+=T;
  }
  if(stat){ stat[0]=(double)n/M; stat[1]= n? sumT/n:0; }
  return n;
}
static inline void deposit(const ray_t *R, int n, double zlo, double zhi, double h, int ng, float *A, int *bb){
  for(int i=0;i<n;i++){
    const ray_t *r=&R[i]; double sa, sb;
    if(fabs(r->dz)>1e-9){ sa=(zlo-r->pz)/r->dz; sb=(zhi-r->pz)/r->dz; if(sa>sb){double t=sa;sa=sb;sb=t;} }
    else { if(r->pz<zlo||r->pz>=zhi) continue; sa=0; sb=r->L; }
    if(sa<0) sa=0; if(sb>r->L) sb=r->L; if(sb<=sa) continue;
    double len=sb-sa; double lat=len*sqrt(fmax(0.0,1-r->dz*r->dz)); int ns=1+(int)(lat/h); double ws=r->w*len/ns, ds=len/ns;
    for(int j=0;j<ns;j++){
      double s=sa+(j+0.5)*ds; double x=r->px+s*r->dx, y=r->py+s*r->dy;
      int ix=(int)((x+1.0)/h), iy=(int)((y+1.0)/h);
      if(ix<0||iy<0||ix>=ng||iy>=ng) continue;
      A[iy*ng+ix]+=(float)ws;
      if(ix<bb[0]) bb[0]=ix; if(ix>bb[1]) bb[1]=ix; if(iy<bb[2]) bb[2]=iy; if(iy>bb[3]) bb[3]=iy;
    }
  }
}
double confocal_signal(double xs, double zN, const double *par, uint64_t seed, double *diag, double *Sk){
  int M=(int)par[7]; double dzs=par[8], h=par[9];
  ray_t *RE=(ray_t*)malloc(sizeof(ray_t)*M), *RD=(ray_t*)malloc(sizeof(ray_t)*M);
  uint64_t s = seed*0x9E3779B97F4A7C15ULL + 0x1234567ULL; if(!s) s=1; for(int i=0;i<8;i++) rng_next(&s);
  double st[4];
  int ne=make_rays(RE,M,0,xs,zN,par,&s,st), nd=make_rays(RD,M,1,xs,zN,par,&s,st+2);
  if(diag){ diag[0]=st[0]; diag[1]=st[1]; diag[2]=st[2]; diag[3]=st[3]; }
  int nslab=(int)ceil(2.0/dzs); dzs=2.0/nslab; int ng=(int)ceil(2.0/h)+2;
  float *E=(float*)calloc((size_t)ng*ng,sizeof(float)), *D=(float*)calloc((size_t)ng*ng,sizeof(float));
  double S=0;
  for(int k=0;k<nslab;k++){
    double zlo=-1+k*dzs, zhi=zlo+dzs; int bb[4]={ng,-1,ng,-1};
    deposit(RE,ne,zlo,zhi,h,ng,E,bb); deposit(RD,nd,zlo,zhi,h,ng,D,bb);
    double sk=0;
    if(bb[1]>=bb[0]){
      for(int iy=bb[2];iy<=bb[3];iy++){ float *e=E+(size_t)iy*ng, *d=D+(size_t)iy*ng; for(int ix=bb[0];ix<=bb[1];ix++){ sk+=(double)e[ix]*d[ix]; e[ix]=0; d[ix]=0; } }
    }
    sk/= (h*h*dzs)*(double)M*(double)M; S+=sk; if(Sk) Sk[k]=sk;
  }
  free(RE); free(RD); free(E); free(D);
  return S;
}
void confocal_batch(int n, const double *xs, const double *zN, const double *par, uint64_t seed0, double *out){
  for(int i=0;i<n;i++) out[i]=confocal_signal(xs[i], zN[i], par, seed0+17*(uint64_t)i+1, 0, 0);
}"""

_lib = None
def lib():
    """compile the ray routine once and load it"""
    global _lib
    if _lib is None:
        os.makedirs(CACHE, exist_ok=True)
        cfile = os.path.join(CACHE, 'dropconf.c'); so = os.path.join(CACHE, 'dropconf.so')
        if not (os.path.exists(so) and os.path.exists(cfile) and open(cfile).read() == C_SRC):
            open(cfile, 'w').write(C_SRC)
            subprocess.run(['cc', '-O3', '-ffast-math', '-shared', '-fPIC', '-o', so, cfile, '-lm'], check=True)
        L = ctypes.CDLL(so)
        L.confocal_batch.restype = None
        L.confocal_batch.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_uint64, ctypes.POINTER(ctypes.c_double)]
        _lib = L
    return _lib

def mkpar(m, nio, smax, zc, a, sig_e, sig_d, M=M_RAYS):
    to = np.tan(np.arcsin(min(nio*smax, 0.999)))
    dz = max(0.004, 0.5*a/max(to, 0.2)); h = max(0.003, a/3.0)
    return (ctypes.c_double*12)(m, nio, smax, zc, a, sig_e, sig_d, M, dz, h, 0.0, 0.0)

def batch(xs, zs, par, seed=11):
    """confocal signal at the nominal focus positions (xs, zs)"""
    xs = np.ascontiguousarray(np.atleast_1d(xs), float); zs = np.ascontiguousarray(np.atleast_1d(zs), float)
    n = len(xs); out = np.zeros(n); idx = np.array_split(np.arange(n), min(N_THREADS, n)); L = lib()
    def work(k):
        ii = idx[k]
        if len(ii) == 0: return
        x = np.ascontiguousarray(xs[ii]); z = np.ascontiguousarray(zs[ii]); o = np.zeros(len(ii))
        L.confocal_batch(len(ii), x.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), z.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), par, ctypes.c_uint64(seed + 1000*k), o.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        out[ii] = o
    with ThreadPoolExecutor(N_THREADS) as ex: list(ex.map(work, range(len(idx))))
    return out

class Matched:
    """immersion matched to the continuous phase: no aberration from the flat coverslip interface"""
    def __init__(s, m, sin_o, a):
        s.gap = 0.5; s.par = mkpar(m, 1.0, sin_o, -1.5, a, a/3.0, a/3.0)
    def S(s, x, zp, seed=11):
        x, zp = np.broadcast_arrays(np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(zp, float)))
        return batch(x.ravel(), zp.ravel(), s.par, seed=seed).reshape(x.shape)

class Objective:
    """real objective: immersion index n_i, flat interface to the oil at a distance gap (in R) below the droplet"""
    def __init__(s, NA, n_i, R_um, a_um, gap, lam_ex=0.561, lam_em=0.60):
        s.gap = gap; s.zc = -(1.0 + gap); s.nio = n_i/N_OIL
        s.par = mkpar(M_IDX, s.nio, NA/n_i, s.zc, a_um/R_um, 0.21*lam_ex/NA/R_um, 0.21*lam_em/NA/R_um)
    def S(s, x, zp, seed=11):     # zp: height after the standard paraxial rescaling by n_oil/n_i
        x, zp = np.broadcast_arrays(np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(zp, float)))
        zN = s.zc + (zp.ravel() - s.zc)*s.nio
        return batch(x.ravel(), zN, s.par, seed=seed).reshape(x.shape)

def erf_edge(x, x0, sg, A, B): return B + 0.5*A*(1 - erf((x - x0)/(np.sqrt(2)*sg)))

def radial_fit(x, y):
    p0 = [x[np.argmax(y < 0.5*np.nanmax(y))] if np.any(y < 0.5*np.nanmax(y)) else x[-1], 0.08, np.nanmax(y), 0.0]
    p, _ = curve_fit(erf_edge, x, y, p0=p0, maxfev=20000); return p[0], abs(p[1])

def axial_edges(zp, y):
    """near and far edge of the on-axis profile, from an error-function fit to each edge"""
    ymax = np.nanmax(y); ic = int(np.argmax(y > 0.5*ymax)); jc = len(y) - 1 - int(np.argmax(y[::-1] > 0.5*ymax)); mid = 0.5*(zp[ic] + zp[jc]); res = {}
    for side, sel, sign in (('lo', zp < mid, -1), ('hi', zp >= mid, +1)):
        f = (lambda x, x0, sg, A, B, sign=sign: erf_edge(sign*x, sign*x0, sg, A, B))
        p, _ = curve_fit(f, zp[sel], y[sel], p0=[zp[ic] if side == 'lo' else zp[jc], 0.05, y[sel].max(), 0.0], maxfev=20000); res[side] = p[0]
    return res

def model_obs(cfg, planes, seed=31):
    """apparent height and outline: half-maximum radius at the given fractions of the apparent height"""
    zp = np.arange(-1.6 - 0.11*cfg.gap, 1.3001, 0.025); y = cfg.S(0.0, zp, seed=21); e = axial_edges(zp, y); lo, hi = e['lo'], e['hi']; H = hi - lo
    xr = np.arange(0.0, 1.1001, 0.02); RF = []; sF = []
    for f in planes:
        pr = cfg.S(xr, lo + f*H, seed=seed + int(1000*f)); r0, s0 = radial_fit(xr, pr); RF.append(r0); sF.append(s0)
    RF = np.array(RF); k = int(np.nanargmax(RF)); RFmax = RF[k]
    if 0 < k < len(planes) - 1:
        pc = np.polyfit(planes[k-1:k+2], RF[k-1:k+2], 2)
        if pc[0] < 0: RFmax = np.polyval(pc, -pc[1]/(2*pc[0]))
    return dict(planes=np.asarray(planes), RF=RF, sF=np.array(sF), RFmax=float(RFmax), H2R=H/2, lo=lo, hi=hi)

def observables(cfg):
    """half-maximum radius at the widest plane, apparent height / 2R after axial rescaling, apparent volume / true volume"""
    r = model_obs(cfg, np.array(PLANES)); v = model_obs(cfg, np.array(VOLUME_PLANES))
    f = np.concatenate([[0.0], v['planes'], [1.0]]); rr = np.concatenate([[0.0], v['RF'], [0.0]])
    V = 0.75*(2*v['H2R'])*np.sum(0.5*(rr[1:]**2 + rr[:-1]**2)*np.diff(f))       # trapezoidal rule with zero radius at both edges, as for the measured outlines
    return r['RFmax'], r['H2R'], V

def objective_case(key, R_um, depth):
    o = OBJECTIVES[key]; return Objective(o['NA'], o['n_i'], R_um, o['a_um'], depth)

def quick_check():
    t0 = time.time(); RF, H, V = observables(Matched(M_IDX, SIN_O, A_OVER_R))
    print("base case, matched immersion : R_F/R %.4f   H'/2R %.4f   V_F/V %.4f   (Table S4: 0.811, 0.894, 0.654)   %.0f s" % (RF, H, V, time.time() - t0), flush=True)
    t0 = time.time(); RF, H, V = observables(objective_case('10x', 50, 1.0))
    print("10x, R = 50 um, depth 1 R    : R_F/R %.4f   H'/2R %.4f   V_F/V %.4f   (Table S3: 0.823, 0.857, 0.639)   %.0f s" % (RF, H, V, time.time() - t0), flush=True)

def all_runs():
    rows = []; t0 = time.time(); Pi0 = A_OVER_R/np.tan(np.arcsin(SIN_O))
    def add(kind, cfg, **kw):
        RF, H, V = observables(cfg); rows.append(dict(kind=kind, RF=RF, H2R=H, V=V, **kw)); print(kind, kw, 'R_F/R %.4f  H/2R %.4f  V %.4f  (%.0f s)' % (RF, H, V, time.time() - t0), flush=True)
    for m in (0.80, 0.85, M_IDX, 0.92, 0.95, 0.98): add('index ratio', Matched(m, SIN_O, A_OVER_R), m=m, sin_o=SIN_O, a_over_R=A_OVER_R)
    for a in (0.007, 0.028, 0.056, 0.112): add('pinhole', Matched(M_IDX, SIN_O, a), m=M_IDX, sin_o=SIN_O, a_over_R=a)
    for so in (0.15, 0.50, 0.76, 0.89): add('aperture', Matched(M_IDX, so, A_OVER_R), m=M_IDX, sin_o=so, a_over_R=A_OVER_R)
    for so in (0.76, 0.89): a = Pi0*np.tan(np.arcsin(so)); add('aperture at fixed Pi', Matched(M_IDX, so, a), m=M_IDX, sin_o=so, a_over_R=a)
    c = Matched(M_IDX, SIN_O, A_OVER_R); c.par[10] = 1.0; add('no Fresnel loss', c, m=M_IDX, sin_o=SIN_O, a_over_R=A_OVER_R)
    for key, R_um, depth in OBJECTIVE_RUNS: add('objective', objective_case(key, R_um, depth), objective=key, R_um=R_um, depth_R=depth)
    cols = ['kind', 'm', 'sin_o', 'a_over_R', 'objective', 'R_um', 'depth_R', 'RF', 'H2R', 'V']; out = os.path.join(HERE, 'data', 'model_runs.csv')
    with open(out, 'w') as fh:
        fh.write(','.join(cols) + '\n')
        for r in rows: fh.write(','.join(('%.5g' % r[c] if isinstance(r.get(c), (int, float, np.floating)) else str(r.get(c, ''))) for c in cols) + '\n')
    print('saved', out)

if __name__ == '__main__':
    all_runs() if (len(sys.argv) > 1 and sys.argv[1] == 'all') else quick_check()
