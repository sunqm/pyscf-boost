#include "dispatch.h"
#include <algorithm>
#include <cmath>
#include <omp.h>
#include <cstdint>
#include <vector>

using std::vector;
constexpr int B = 56; // libcgto BLKSIZE

// Original Becke partition. Keep the atom products local to one spatial block.
extern "C" void DFT_KERNEL(partition)(int n, int ng, const double *xyz, const double *atoms,
                          const double *inv, const double *adjust, const int *owner,
                          const double *vol, double *out) {
#pragma omp parallel
    {
        vector<double> buf(2*n*B);
        double *r = buf.data(), *p = r+n*B;
#pragma omp for schedule(static)
        for (int g=0; g<ng; g+=B) {
            int m = std::min(B, ng-g);
            for (int i=0; i<n; ++i) {
#pragma omp simd
                for (int k=0; k<m; ++k) {
                    double x = xyz[g+k]-atoms[3*i];
                    double y = xyz[ng+g+k]-atoms[3*i+1];
                    double z = xyz[2*ng+g+k]-atoms[3*i+2];
                    r[i*B+k] = std::sqrt(x*x+y*y+z*z);
                    p[i*B+k] = 1;
                }
                for (int j=0; j<i; ++j) {
                    double a = adjust[i*n+j], d = inv[i*n+j];
#pragma omp simd
                    for (int k=0; k<m; ++k) {
                        double s = (r[i*B+k]-r[j*B+k])*d;
                        s += a*(1-s*s);
                        for (int t=0; t<3; ++t) s = (3-s*s)*s*.5;
                        p[i*B+k] *= .5-.5*s;
                        p[j*B+k] *= .5+.5*s;
                    }
                }
            }
            double sum[B] = {};
            for (int i=0; i<n; ++i)
                for (int k=0; k<m; ++k) sum[k] += p[i*B+k];
            for (int k=0; k<m; ++k)
                out[g+k] = vol[g+k]*p[owner[g+k]*B+k]/sum[k];
        }
    }
}

// ABI of PySCF's grid_ao_drv.h and grid_ao_drv.c.
using Eval = void (*)(double*,double*,double*,double*,double*,double*,double*,
                      int,int,int,size_t,size_t,size_t);
using Exp = int (*)(double*,double*,double*,double*,int,int,int,size_t,double);
using Iter = void (*)(Eval,Exp,double,size_t,size_t,size_t,int*,int*,int*,double*,
                      double*,double*,uint8_t*,int*,int,int*,int,double*);

// Each panel stores only nonzero shells, in descending screening bins after the first shell. The last grid
// block is zero padded. libcgto expects a coordinate stride of B.
extern "C" void DFT_KERNEL(panels)(Iter iter, Eval eval, Exp exp, int natm, int nbas,
                       int *atm, int *bas, double *env, int *loc, int ng,
                       double *coords, uint8_t *mask, int *offset, int *index,
                       int *shell, double *ao) {
#pragma omp parallel
    {
        vector<int> compact(8*nbas), pos(nbas+1);
        vector<double> buf(B*(3*natm+80+512+1));
        vector<uint8_t> active(nbas,1);
        int param[] = {1,4};
#pragma omp for schedule(dynamic,4)
        for (int b=0; b<(ng+B-1)/B; ++b) {
            int ns=0, n=0, start=offset[b];
            int next[256] = {};
            uint8_t *s=mask+b*nbas;
            for (int i=0; i<nbas; ++i) {
                if (!s[i]) continue;
                // libcgto uses the first shell as the base of its output.
                next[ns ? s[i] : 255] += loc[i+1]-loc[i];
                ++ns;
            }
            if (!ns) continue;
            for (int k=255; k>=0; --k) {
                int width=next[k];
                next[k]=n;
                n+=width;
            }
            ns=0;
            for (int i=0; i<nbas; ++i) {
                if (!s[i]) continue;
                std::copy_n(bas+8*i,8,compact.data()+8*ns);
                int &off=next[ns ? s[i] : 255];
                pos[ns++] = off;
                for (int j=loc[i]; j<loc[i+1]; ++j) {
                    index[start+off] = j;
                    shell[start+off++] = i;
                }
            }
            pos[ns] = n;
            int slice[] = {0,ns};
            iter(eval,exp,1.,n,B,B,param,slice,pos.data(),buf.data(),
                 ao+size_t(start)*4*B,coords+b*3*B,active.data(),
                 atm,natm,compact.data(),ns,env);
        }
    }
}

// Skilling's Hilbert transform on a 16-bit grid.
extern "C" void DFT_KERNEL(hilbert)(int n, double *coords, double *origin, double scale, int64_t *keys) {
#pragma omp parallel for
    for (int i=0; i<n; ++i) {
        int x[3];
        for (int j=0; j<3; ++j) x[j] = int((coords[3*i+j]-origin[j])*scale);
        for (int q=32768; q>1; q>>=1) {
            for (int &v : x) {
                if (v&q) x[0] ^= q-1;
                else {
                    int swap = (x[0]^v)&(q-1);
                    x[0] ^= swap;
                    v ^= swap;
                }
            }
        }
        x[1] ^= x[0];
        x[2] ^= x[1];
        int flip = 0;
        for (int q=32768; q>1; q>>=1)
            if (x[2]&q) flip ^= q-1;
        int64_t key = 0;
        for (int bit=15; bit>=0; --bit)
            for (int v : x) key = (key<<1) | (((v^flip)>>bit)&1);
        keys[i] = key;
    }
}

// Apply the shell-pair mask once per density instead of once per panel.
extern "C" void DFT_KERNEL(mask_dm)(int nbas, const int *loc, const uint8_t *pairs,
                                    const double *dm, double *out) {
    int nao=loc[nbas];
#pragma omp parallel for schedule(static)
    for (int i=0; i<nbas; ++i) {
        const uint8_t *keep=pairs+i*nbas;
        for (int j=loc[i]; j<loc[i+1]; ++j) {
            const double *src=dm+size_t(j)*nao;
            double *dst=out+size_t(j)*nao;
            for (int k=0; k<nbas; ++k) {
                for (int l=loc[k]; l<loc[k+1]; ++l)
                    dst[l]=keep[k] ? src[l] : 0;
            }
        }
    }
}

// Accumulation is triangular in local order, so a global AO pair can
// have contributions on either side of the diagonal. Apply the symmetric
// geometry mask once while collecting the two halves in place.
extern "C" void DFT_KERNEL(finish_v)(int nbas, const int *loc, const uint8_t *pairs,
                                     double *v) {
    size_t nao=loc[nbas];
#pragma omp parallel for schedule(dynamic,8)
    for (int i=0; i<nbas; ++i) {
        for (int j=0; j<=i; ++j) {
            bool keep=pairs[i*nbas+j];
            for (int a=loc[i]; a<loc[i+1]; ++a) {
                for (int b=loc[j]; b<std::min(a,loc[j+1]); ++b) {
                    double x=keep ? v[a*nao+b]+v[b*nao+a] : 0.;
                    v[a*nao+b]=v[b*nao+a]=x;
                }
                if (!keep && i==j) v[a*nao+a]=0.;
            }
        }
    }
}

using Gemm = void (*)(const char*,const char*,const int*,const int*,const int*,
                      const double*,const double*,const int*,const double*,const int*,
                      const double*,double*,const int*);

// Pack only active submatrices. The grid index is contiguous in every AO panel.
extern "C" void DFT_KERNEL(contract)(Gemm gemm, int matrix, int nc, int nb, int nao, int nbas,
                         int *offset, int *index, int *shell, uint8_t *mask,
                         int bins, double *ao, double *dm,
                         double *rho, double *v) {
    const double one=1, zero=0;
    int ng=nb*B;
    vector<omp_lock_t> locks(matrix ? nao : 0);
    for (auto &lock : locks) omp_init_lock(&lock);
#pragma omp parallel
    {
        vector<double> work;
#pragma omp for schedule(dynamic,4)
        for (int b=0; b<nb; ++b) {
            int start=offset[b], n=offset[b+1]-start;
            if (!n) continue;
            int *idx=index+start, *sh=shell+start;
            uint8_t *s=mask+b*nbas;
            double *a=ao+size_t(start)*4*B;
            double *r=rho+b*B;
            int count=(nc==5 ? 4 : 1);
            int stride=n*B;
            const int band=matrix ? 48 : 24;
            // A density band is consumed immediately. Only the XC matrix
            // product needs all the previous bands for symmetrization.
            size_t tile_size=size_t(matrix ? n : std::min(n,band))*n;
            size_t needed=tile_size+count*stride;
            if (work.size()<needed) work.resize(needed);
            double *tile=work.data(), *tmp=tile+tile_size;
            // Sorted bins give a staircase of admissible pairs. Round each
            // step outwards to keep BLAS calls large, then mask the boundary.
            int first=1;
            while (first<n && sh[first]==sh[0]) ++first;
            auto limit = [&](int i) {
                int j=n;
                int need=bins-s[sh[i]];
                while (j>first && s[sh[j-1]]<need) --j;
                return j;
            };
            // A row can use one contiguous interval. The first shell
            // is kept at offset zero for libcgto, outside the bin ordering.
            int end=n;
            auto row_begin = [&](int i) {
                int need=bins-s[sh[i]];
                if (i==first) end=n;
                while (end>first && s[sh[end-1]]<need) --end;
                return s[sh[0]]>=need ? 0 : first;
            };
            if (!matrix) {
                for (int i0=0; i0<n; i0+=band) {
                    int width=std::min(band,n-i0);
                    int k=i0>=first ? limit(i0) : n;
                    for (int i=i0; i<i0+width; ++i) {
                        const double *row=dm+size_t(idx[i])*nao;
                        int begin=row_begin(i);
                        double *dst=tile+(i-i0)*n;
                        std::fill(dst,dst+begin,0.);
#pragma omp simd
                        for (int j=begin; j<end; ++j)
                            dst[j]=row[idx[j]];
                        std::fill(dst+end,dst+k,0.);
                    }
                    gemm("N","N",&B,&width,&k,&one,a,&B,tile,&n,&zero,tmp+i0*B,&B);
                    if (nc==5) {
                        // Tau is a quadratic form in each derivative. Count
                        // off-diagonal bands twice and the diagonal band once.
                        int kt=std::min(k,i0+width);
                        for (int i=i0; i<i0+width; ++i)
                            for (int j=i0; j<kt; ++j)
                                tile[(i-i0)*n+j]*=.5;
                        const double two=2.;
                        for (int c=1; c<4; ++c)
                            gemm("N","N",&B,&width,&kt,&two,a+c*stride,&B,tile,&n,
                                 &zero,tmp+c*stride+i0*B,&B);
                    }
                }
                for (int i=0; i<stride; i+=B) {
#pragma omp simd
                    for (int k=0; k<B; ++k) {
                        int h=i+k;
                        r[k]+=tmp[h]*a[h];
                        r[ng+k]+=2*tmp[h]*a[stride+h];
                        r[2*ng+k]+=2*tmp[h]*a[2*stride+h];
                        r[3*ng+k]+=2*tmp[h]*a[3*stride+h];
                    }
                    if (nc==5) {
#pragma omp simd
                        for (int k=0; k<B; ++k) {
                            int h=i+k;
                            r[4*ng+k]+=.5*(tmp[stride+h]*a[stride+h]
                                          +tmp[2*stride+h]*a[2*stride+h]
                                          +tmp[3*stride+h]*a[3*stride+h]);
                        }
                    }
                }
            } else {
                for (int i=0; i<stride; i+=B) {
#pragma omp simd
                    for (int k=0; k<B; ++k) {
                        int h=i+k;
                        tmp[h]=.5*r[k]*a[h] + r[ng+k]*a[stride+h]
                              + r[2*ng+k]*a[2*stride+h] + r[3*ng+k]*a[3*stride+h];
                    }
                    if (nc==5) {
#pragma omp simd
                        for (int k=0; k<B; ++k) {
                            int h=i+k;
                            double wt=.25*r[4*ng+k];
                            tmp[stride+h]=wt*a[stride+h];
                            tmp[2*stride+h]=wt*a[2*stride+h];
                            tmp[3*stride+h]=wt*a[3*stride+h];
                        }
                    }
                }
                for (int i0=0; i0<n; i0+=band) {
                    int width=std::min(band,n-i0);
                    int k=i0>=first ? limit(i0) : n;
                    gemm("T","N",&k,&width,&B,&one,a,&B,tmp+i0*B,&B,&zero,tile+i0*n,&n);
                }
                for (int i0=0; i0<n; i0+=band) {
                    int width=std::min(band,n-i0);
                    int k=i0>=first ? std::min(limit(i0),i0+width) : i0+width;
                    // The kinetic term is symmetric. Form just its lower
                    // block triangle after combining both GGA contributions.
                    for (int i=i0; i<i0+width; ++i)
                        for (int j=0; j<std::min(k,i+1); ++j)
                            tile[i*n+j]+=tile[j*n+i];
                    double two=2;
                    for (int c=1; c<count; ++c)
                        gemm("T","N",&k,&width,&B,&two,a+c*stride,&B,tmp+c*stride+i0*B,
                             &B,&one,tile+i0*n,&n);
                    for (int i=i0; i<i0+width; ++i) {
                        double *row=v+size_t(idx[i])*nao;
                        int begin=row_begin(i);
                        int stop=std::min(end,i+1);
                        if (begin>=stop) continue;
                        omp_set_lock(&locks[idx[i]]);
                        for (int j=begin; j<stop; ++j)
                            row[idx[j]]+=tile[i*n+j];
                        omp_unset_lock(&locks[idx[i]]);
                    }
                }
            }
        }
    }
    for (auto &lock : locks) omp_destroy_lock(&lock);
}
