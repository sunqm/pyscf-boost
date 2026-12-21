#include "dispatch.h"
#include <algorithm>
#include <cmath>
#include <omp.h>
#include <cstdint>
#include <vector>
#include <immintrin.h>

#ifdef __AVX512F__
#include "numint_avx512.h"
#else
#include "numint_avx2.h"
#endif

using std::vector;
constexpr int B = DFT_PANEL_SIZE;
// Stagger the L1 cache sets for consecutive AO columns.
constexpr int meta_pitch=4*B+8;
constexpr int CGTO = 56; // libcgto grid and primitive strides
constexpr int M = 32; // one libcgto call
static_assert(B % M == 0 && M <= CGTO);

// A shell that fails even against the strongest partner contributes to
// neither density nor matrix. Keep only a threshold and width per panel.
extern "C" void DFT_KERNEL(widths)(int nb, int nbas, int bins, const int *loc,
                                   const uint8_t *mask, int *lowest, int *width) {
#pragma omp parallel for schedule(static)
    for (int b=0; b<nb; ++b) {
        const uint8_t *s=mask+size_t(b)*nbas;
        int lo=std::max(1,bins-*std::max_element(s,s+nbas));
        int n=0;
#pragma omp simd reduction(+:n)
        for (int i=0; i<nbas; ++i)
            if (s[i]>=lo) n+=loc[i+1]-loc[i];
        lowest[b]=lo;
        width[b]=n;
    }
}

extern "C" int DFT_KERNEL(gaussian)(double*,double*,double*,double*,int,int,int,size_t,double);
extern "C" void DFT_KERNEL(spherical)(double*,int,int,int,const double*,const double*,
                                      const double*,int,int,double,double*);

// Process active shells in atom order. Write AOs in descending bin order,
// so all eligible partners form a prefix of each row.
static void eval_panel(int b, Spherical c2s, Factor factor, Eval eval, const double *norm,
                       int nbas, int *atm, int *bas, double *env, int *loc,
                       double *coords, uint8_t *mask, int *lowest, int *active, int *index,
                       uint8_t *label, double *ao, vector<double> &cart, bool meta) {
    // libcgto uses two NPRIMAX x BLKSIZE buffers for exponents.
    alignas(64) double xyz[4*B], prim[80*B];
    int n=0, nshell=0;
    int next[256] = {};
    uint8_t *s=mask+size_t(b)*nbas;
    for (int i=0; i<nbas; ++i) {
        if (s[i]<lowest[b]) continue;
        active[nshell++]=i;
        next[s[i]]+=loc[i+1]-loc[i];
    }
    for (int k=255; k>0; --k) {
        int width=next[k];
        next[k]=n;
        n+=width;
    }
    // A meta-GGA product spans all four fields. GGA density only needs
    // the values, so retain a contiguous plane for each field there.
    int pitch=meta ? meta_pitch : B;
    int stride=meta ? B : n*B;
    int atom=-1;
    for (int u=0; u<nshell; ++u) {
        int i=active[u];
        int &off=next[s[i]];
        double *dst=ao+off*pitch;
        for (int j=loc[i]; j<loc[i+1]; ++j) {
            index[off]=j;
            label[off++]=s[i];
        }

        // libcint BAS_SLOTS = 8, ATM_SLOTS = 6, PTR_COORD = 1.
        int *sh=bas+8*i;
        int l=sh[1], np=sh[2], nc=sh[3];
        double *r=env+atm[6*sh[0]+1], *alpha=env+sh[5], *coeff=env+sh[6];
        if (atom!=sh[0]) {
            atom=sh[0];
#pragma omp simd
            for (int k=0; k<B; ++k) {
                const double *p=coords+size_t(b)*3*B+k;
                double x=p[0]-r[0], y=p[B]-r[1], z=p[2*B]-r[2];
                xyz[k]=x;
                xyz[B+k]=y;
                xyz[2*B+k]=z;
                xyz[3*B+k]=x*x+y*y+z*z;
            }
        }
        if (l<2 || (l<=4 && c2s)) {
            DFT_KERNEL(spherical)(dst,pitch,stride,l,xyz,alpha,coeff,np,nc,norm[l],prim);
            continue;
        }
        bool convert=c2s && l>=2;
        int m=(l+1)*(l+2)/2;
        int dim=convert ? 2*l+1 : m;
        int need=4*nc*B*((convert ? m : 0)+(meta ? dim : 0));
        if (cart.size()<size_t(need)) cart.resize(need);
        double *target=convert || meta ? cart.data() : dst;
        double *shell=meta ? cart.data()+need-4*nc*dim*B : dst;
        for (int t=0; t<B/M; ++t) {
            alignas(64) double slice[3*CGTO];
            for (int d=0; d<3; ++d)
                std::copy_n(xyz+d*B+t*M,M,slice+d*CGTO);
            DFT_KERNEL(gaussian)(prim,slice,alpha,coeff,l,np,nc,M,factor(l));
            eval(target+t*M,r,prim,slice,alpha,coeff,env,l,np,nc,convert || meta ? nc*m : n,B,M);
        }
        if (convert) {
            for (int d=0; d<4; ++d)
                for (int j=0; j<nc; ++j)
                    c2s(shell+(d*(meta ? nc*dim : n)+j*dim)*B,cart.data()+(d*nc+j)*m*B,B,B,l);
        }
        if (meta) {
            for (int j=0; j<nc*dim; ++j)
                for (int d=0; d<4; ++d)
                    std::copy_n(shell+(d*nc*dim+j)*B,B,dst+j*pitch+d*B);
        }
    }
}

// Shell maxima of a Hermitian real density. Inspect just the lower
// triangle of shell blocks, including the complete diagonal blocks.
extern "C" void DFT_KERNEL(bounds)(int nbas, const int *loc, const double *dm, double *out) {
    int nao=loc[nbas];
#pragma omp parallel for schedule(static,4)
    for (int i=0; i<nbas; ++i) {
        for (int j=0; j<=i; ++j) {
            double m=0.;
            for (int a=loc[i]; a<loc[i+1]; ++a)
                for (int b=loc[j]; b<loc[j+1]; ++b)
                    m=std::max(m,std::abs(dm[size_t(a)*nao+b]));
            out[size_t(i)*nbas+j]=out[size_t(j)*nbas+i]=m;
        }
    }
}

// Apply the shell-pair mask once per density instead of once per panel.
extern "C" void DFT_KERNEL(mask_dm)(int nbas, const int *loc, const uint8_t *pairs,
                                    const double *dm, double *out) {
    int nao=loc[nbas];
#pragma omp parallel for schedule(static)
    for (int i=0; i<nbas; ++i) {
        const uint8_t *keep=pairs+size_t(i)*nbas;
        // Adjacent shells commonly have the same overlap decision.
        // Copy or clear a whole contiguous run for every AO on the bra.
        for (int k=0; k<nbas; ) {
            int begin=k;
            while (++k<nbas && keep[k]==keep[begin]) {}
            int len=loc[k]-loc[begin];
            for (int j=loc[i]; j<loc[i+1]; ++j) {
                size_t off=size_t(j)*nao+loc[begin];
                if (keep[begin]) std::copy_n(dm+off,len,out+off);
                else std::fill_n(out+off,len,0.);
            }
        }
    }
}

// Accumulation is triangular in local order, so a global AO pair can
// have contributions on either side of the diagonal. Apply the symmetric
// geometry mask once while collecting the two halves in place.
extern "C" void DFT_KERNEL(finish_v)(int nbas, int copies, const int *loc, const uint8_t *pairs,
                                     double *v) {
    size_t nao=loc[nbas];
    if (copies>1) {
#pragma omp parallel for schedule(static)
        for (size_t i=0; i<nao; ++i) {
            double *row=v+i*nao;
            for (int t=1; t<copies; ++t) {
                double *src=row+t*nao*nao;
#pragma omp simd
                for (size_t j=0; j<nao; ++j) row[j]+=src[j];
            }
        }
    }
#pragma omp parallel for schedule(dynamic,8)
    for (int i=0; i<nbas; ++i) {
        for (int j=0; j<=i; ++j) {
            bool keep=pairs[size_t(i)*nbas+j];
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

extern "C" int DFT_KERNEL(pbe)(int, double, const double *, const double *, double *, int);

extern "C" int DFT_KERNEL(r2scan)(int, const double *, const double *, const double *, double *, int);

// Keep spin-interleaved LibXC inputs, component outputs and the
// derivative chain rule in worker-local storage.
static void eval_weights(int local_id, LDA lda, GGA gga, MGGA mgga, int nfn, void *const *xc,
                         const int *nvar, const double *fac, int ns, int nc, int size,
                         const double *rho, const double *weights, double *exc, double *wv) {
    alignas(64) double density[2*B], sigma[3*B], tau[2*B], lapl[2*B];
    const int ng=ns==1 ? 1 : 3;
    for (int s=0; s<ns; ++s) {
        const double *d=rho+s*nc*B;
        for (int g=0; g<B; ++g) {
            double x=d[B+g], y=d[2*B+g], z=d[3*B+g];
            density[g*ns+s]=d[g];
            sigma[g*ng+2*s]=x*x+y*y+z*z;
            if (nc==5) tau[g*ns+s]=d[4*B+g];
        }
    }
    if (ns==2) {
        const double *u=rho, *d=rho+nc*B;
        for (int g=0; g<B; ++g)
            sigma[3*g+1]=u[B+g]*d[B+g]+u[2*B+g]*d[2*B+g]+u[3*B+g]*d[3*B+g];
    }
    alignas(64) double raw[8*B]={}, buf[8*B];
    if (local_id) {
        int done = local_id==497 ? DFT_KERNEL(r2scan)(B,density,sigma,tau,raw,ns)
                                : DFT_KERNEL(pbe)(B,local_id==406 ? .75 : 1.,density,sigma,raw,ns);
        if (done) nfn=0;
    }
    for (int i=0; i<nfn; ++i) {
        double *v=buf+B, *vs=v+ns*B, *vt=vs+ng*B;
        if (nvar[i]==5)
            mgga(xc[i],B,density,sigma,density,tau,buf,v,vs,lapl,vt);
        else if (nvar[i]==4)
            gga(xc[i],B,density,sigma,buf,v,vs);
        else
            lda(xc[i],B,density,buf,v);
        int len=1+ns+(nvar[i]>=4 ? ng : 0)+(nvar[i]==5 ? ns : 0);
        for (int j=0; j<len*B; ++j) raw[j]+=fac[i]*buf[j];
    }
    std::copy_n(raw,size,exc);
    const double *v=raw+B, *vs=v+ns*B, *vt=vs+ng*B;
    for (int s=0; s<ns; ++s) {
        double *out=wv+s*nc*B;
        const double *d=rho+s*nc*B;
        for (int g=0; g<size; ++g) {
            out[g]=weights[g]*v[g*ns+s];
            double w=2*vs[g*ng+2*s];
            for (int c=1; c<=3; ++c) {
                double grad=w*d[c*B+g];
                if (ns==2) grad+=vs[3*g+1]*rho[((1-s)*nc+c)*B+g];
                out[c*B+g]=weights[g]*grad;
            }
            if (nc==5) out[4*B+g]=weights[g]*vt[g*ns+s];
        }
    }
}

// A SIMD lane represents one point for density or one bra AO for V.
// Accumulate an entire tile before storing any result.
constexpr int mr=rows*lanes;
template<bool reflect=false, int nr=rows, int nc=cols>
__attribute__((always_inline)) static inline void contract_tile(int depth,
                       const double *__restrict__ a, int lda,
                       const double *__restrict__ b, int ldb,
                       double *__restrict__ v, int ldv) {
    Vec sum[nc][nr]={};
    if constexpr (reflect && preload_reflected) {
#pragma GCC unroll 12
        for (int i=0; i<nc; ++i)
#pragma GCC unroll 4
            for (int j=0; j<nr; ++j)
                sum[i][j]=loadv(v+i*ldv+j*lanes);
    }
#pragma GCC unroll 2
    for (int k=0; k<depth; ++k) {
        Vec x[nr];
#pragma GCC unroll 4
        for (int j=0; j<nr; ++j) x[j]=loadv(a+size_t(k)*lda+lanes*j);
#pragma GCC unroll 12
        for (int i=0; i<nc; ++i) {
            double y=b[reflect ? k*ldb+i : i*ldb+k];
#pragma GCC unroll 4
            for (int j=0; j<nr; ++j)
                sum[i][j]+=x[j]*y;
        }
    }
#pragma GCC unroll 12
    for (int i=0; i<nc; ++i)
#pragma GCC unroll 4
        for (int j=0; j<nr; ++j) {
            double *dst=v+i*ldv+j*lanes;
            Vec x=sum[i][j];
            if constexpr (reflect && !preload_reflected) x+=loadv(dst);
            storev(dst,x);
        }
}

template<int depth>
__attribute__((noinline)) static void matrix_tile(const double *a, int lda,
                       const double *b, double *v, int ldv, int left) {
    if (left<=lanes)
        contract_tile<false,1>(depth,a,lda,b,depth,v,ldv);
    else if (rows==3 && left<=2*lanes)
        contract_tile<false,2>(depth,a,lda,b,depth,v,ldv);
    else
        contract_tile(depth,a,lda,b,depth,v,ldv);
}

static int padded_cols(int n) {
    return (n+cols-1)/cols*cols;
}

// AO times a packed D band, with a zero-padded edge.
constexpr int dc=6, dm_rows=lanes/2, density_band=24;
static_assert(density_band%dc==0);  // Only the last band needs edge padding.
static int padded_d(int n) { return (n+dc-1)/dc*dc; }

template<int m, bool reflect=false>
__attribute__((always_inline)) static inline void density_product(int k, const double *a,
                    const double *d, int ldd, double *out) {
    constexpr int lda=m==B ? B : meta_pitch;
    for (int g=0; g<m; g+=lanes*dm_rows)
        contract_tile<reflect,dm_rows,dc>(k,a+g,lda,d,ldd,out+g,m);
}

// Pack only active submatrices. The grid index is contiguous in every AO panel.
extern "C" void DFT_KERNEL(integrate)(int nc, int nb, int nao, int copies,
                         const int *widths, int local_id,
                         int ns, int dbins, int vbins, double scale, int max_width, double *dms,
                         double *vs, Spherical c2s, Factor factor,
                         Eval eval, int nbas, int *atm, int *bas, double *env,
                         int *loc, double *coords, uint8_t *mask, int *lowest,
                         LDA lda, GGA gga, MGGA mgga, int nfn, void *const *xc,
                         const int *nvar, const double *fac,
                         double *weights, int size, double *totals,
                         const double *prev_wv, double *next_wv) {
    constexpr int ng=B, fields=4*B;
    double norm[5];
    for (int l=0; l<=4; ++l) norm[l]=factor(l);
    // Bounds indexed by the sum of two AO labels. Keep at least the
    // panel interval implied by any one density element in a band.
    double threshold[511]={};
    // Leave 10 bins of margin when trimming small D coefficients. Discounting
    // these terms too early distorts density derivatives in diffuse tails.
    constexpr int trim_margin=10;
    // A zero scale disables coefficient trimming for strongly imbalanced densities.
    if (scale>0.)
        for (int t=std::max(dbins,0); t<=510; ++t)
            threshold[t]=std::exp((dbins-trim_margin-1-t)/scale);
    bool shared=omp_get_max_threads()>copies;
    vector<omp_lock_t> locks(shared ? nao : 0);
    for (auto &lock : locks) omp_init_lock(&lock);
#pragma omp parallel reduction(+:totals[:3])
    {
        vector<double> work, cart;
        vector<double> transpose_buf;
        int local=shared ? 0 : omp_get_thread_num();
        vector<int> index(max_width), active(nbas);
        vector<uint8_t> label(max_width);
        // Each worker consumes a complete panel before moving to the next.
        vector<double> panel(size_t(max_width)*(nc==5 ? meta_pitch : 4*B)+8);
        double *ao=reinterpret_cast<double *>((uintptr_t(panel.data())+63) & ~uintptr_t(63));
#pragma omp for schedule(dynamic,4)
        for (int b=0; b<nb; ++b) {
            eval_panel(b,c2s,factor,eval,norm,nbas,atm,bas,env,loc,coords,mask,
                       lowest,active.data(),index.data(),label.data(),ao,cart,nc==5);
            alignas(64) double den[10*B]={}, wv[10*B]={};
            int prefix=0, ldb=0;
            double *bra=nullptr;
            for (int pass=0; pass<3; ++pass) {
                bool matrix=pass==2;
                int base_bins=matrix ? vbins : dbins;
                if (pass==1) {
                    // Pair screening can break positivity in the far tail.
                    // Retry only affected panels with all active AO pairs
                    // before passing a negative spin density to LibXC.
                    double low=0.;
                    for (int spin=0; spin<ns; ++spin) {
                        double *d=den+spin*nc*B;
#pragma omp simd reduction(min:low)
                        for (int k=0; k<B; ++k) {
                            low=std::min(low,d[k]);
                            if (nc==5) low=std::min(low,d[4*B+k]);
                        }
                    }
                    // Zero scale disables coefficient trimming, but positive
                    // dbins can still exclude AO pairs.
                    if (low>=0. || (scale==0. && dbins<=0)) continue;
                    std::fill_n(den,ns*nc*B,0.);
                    base_bins=0;
                }
                if (matrix) {
                    alignas(64) double exc[B];
                    int len=std::min(B,size-b*B);
                    eval_weights(local_id,lda,gga,mgga,nfn,xc,nvar,fac,ns,nc,len,
                                 den,weights+b*B,exc,wv);
                    // Accumulate electron counts and energy before the panel goes cold.
                    for (int u=0; u<ns; ++u) {
                        double number=0., energy=0.;
#pragma omp simd reduction(+:number,energy)
                        for (int k=0; k<len; ++k) {
                            double w=den[u*nc*B+k]*weights[b*B+k];
                            number+=w;
                            energy+=w*exc[k];
                        }
                        totals[u]+=number;
                        totals[2]+=energy;
                    }
                    // Only the matrix contraction is linear in the weighted
                    // derivatives. Save their full values before differencing.
                    if (next_wv) {
                        const int count=ns*nc*B;
                        const size_t off=size_t(b)*count;
                        std::copy_n(wv,count,next_wv+off);
                        if (prev_wv) {
#pragma omp simd
                            for (int i=0; i<count; ++i) wv[i]-=prev_wv[off+i];
                        }
                    }
                }
                const int group=!matrix && nc==5 ? ns : 1;
                for (int spin=0; spin<ns; spin+=group) {
                    int n=widths[b];
                    if (!n) continue;
                    int *idx=index.data();
                    uint8_t *s=label.data();
                    double *a=ao;
                    // Consecutive spin channels reuse the same compact AO panel.
                    double *dm=dms+size_t(spin)*nao*nao;
                    double *v=vs+size_t(spin*copies+local)*nao*nao;
                    double *r=(matrix ? wv : den)+spin*nc*B;
                    int count=(nc==5 ? 4 : 1);
                    int stride=n*B;
                    // Fill one density microkernel across all meta-GGA spin channels.
                    const int band=matrix ? cols : (nc==5 ? dc/group : density_band);
                    // The first p AOs interact with each other. All other AOs
                    // interact only with a prefix of these p.
                    int bins=base_bins, p=0;
                    if (matrix) {
                        // The weighted XC kernel can be tiny even on dense AO panels.
                        // Estimate its size after summing both symmetric contributions.
                        double mag=0.;
#pragma omp simd reduction(+:mag)
                        for (int k=0; k<B; ++k)
                            mag+=std::abs(r[k])+2*(std::abs(r[ng+k])+std::abs(r[2*ng+k])
                                                  +std::abs(r[3*ng+k]));
                        if (nc==5) {
#pragma omp simd reduction(+:mag)
                            for (int k=0; k<B; ++k) mag+=1.5*std::abs(r[4*ng+k]);
                        }
                        if (mag==0.) continue;
                        if (mag<1.) bins+=int(-scale*std::log(mag));
                        while (p<n && 2*s[p]>=bins) ++p;
                        if (!p) continue;
                        // Later weights can disqualify entire trailing AO rows.
                        while (s[n-1]+s[0]<bins) --n;
                    }
                    if (p>prefix) {
                        prefix=p;
                        ldb=(p+mr-1)/mr*mr;
                        int depth=nc==5 ? fields : 2*B;
                        size_t len=size_t(ldb)*depth+8;
                        if (transpose_buf.size()<len) transpose_buf.resize(len);
                        bra=reinterpret_cast<double *>((uintptr_t(transpose_buf.data())+63) & ~uintptr_t(63));
                        if (nc==5) {
                            for (int j=0; j<p; j+=mr)
                                transpose_ao(std::min(mr,p-j),fields,a+j*meta_pitch,bra+j*fields,mr,meta_pitch);
                        } else {
                            for (int j=0; j<p; j+=mr)
                                transpose_ao(std::min(mr,p-j),B,a+j*B,bra+2*j*B,mr);
                        }
                    }
                    int core=nc==5 ? 0 : p;
                    int ldv=ldb, padded=padded_cols(core);
                    size_t tile_size=matrix ? size_t(band)*ldv
                                            : size_t(band)*padded_d(n)*group;
                    int step=matrix ? (nc==5 ? band : 2*std::max(band,padded))*B
                                    : (nc==5 ? group*band : padded_d(n))*B;
                    if (work.size()<tile_size+count*step+16)
                        work.resize(tile_size+count*step+16);
                    double *tile=reinterpret_cast<double *>((uintptr_t(work.data())+63) & ~uintptr_t(63));
                    double *tmp=reinterpret_cast<double *>((uintptr_t(tile+tile_size)+63) & ~uintptr_t(63));
                    // Sorted bins give a staircase of admissible pairs. Round each
                    // step outwards to fill register tiles, then mask the boundary.
                    auto limit = [&](int i, int j) {
                        int need=bins-s[i];
                        while (j>0 && s[j-1]<need) --j;
                        return j;
                    };
                    int end=n;
                    if (!matrix) {
                        int used=0;
                        for (int i0=0; i0<n; i0+=band) {
                            int width=std::min(band,n-i0);
                            // Sorted labels only shorten the partner prefix across bands.
                            int k=0, before=end, ld;
                            if constexpr (clip_to_diagonal_first) {
                                // Keep a valid stride even for an empty prefix.
                                ld=std::max(1,limit(i0,std::min(end,i0+width)));
                            } else {
                                before=limit(i0,end);
                                if (!before) break;
                                ld=std::min(before,i0+width);
                            }
                            if (nc==4 && ld<i0) ld=padded_d(ld);
                            for (int u=0; u<group; ++u) {
                                int extent=0;
                                end=before;
                                const double *d=dm+size_t(u)*nao*nao;
                                auto row_end = [&](int i,const double *row) {
                                    end=limit(i,end);
                                    int stop=std::min(end,ld);
                                    if (pass==0)
                                        while (stop>extent && std::abs(row[idx[stop-1]])<threshold[s[i]+s[stop-1]]) --stop;
                                    extent=std::max(extent,stop);
                                    return stop;
                                };
                                for (int i=i0; i<i0+width; ++i) {
                                    const double *row=d+size_t(idx[i])*nao;
                                    int stop=row_end(i,row);
                                    double *dst=tile+(u*width+i-i0)*ld;
                                    int mid=nc==5 ? std::min(i0,stop) : stop;
                                    // Pair independent indexed loads into contiguous stores.
                                    int j=0;
                                    if (nc==4 && i+1<i0+width) {
                                        // Reuse the index loads across adjacent rows.
                                        ++i;
                                        const double *other=d+size_t(idx[i])*nao;
                                        int second=row_end(i,other);
                                        int common=std::min(stop,second);
                                        for (; j+1<common; j+=2) {
                                            int x=idx[j], y=idx[j+1];
                                            _mm_storeu_pd(dst+j,_mm_set_pd(row[y],row[x]));
                                            _mm_storeu_pd(dst+ld+j,_mm_set_pd(other[y],other[x]));
                                        }
                                        for (int h=j; h<second; ++h)
                                            dst[ld+h]=other[idx[h]];
                                        std::fill(dst+ld+second,dst+2*ld,0.);
                                    }
                                    for (; j+3<mid; j+=4) {
                                        _mm_storeu_pd(dst+j,_mm_set_pd(row[idx[j+1]],row[idx[j]]));
                                        _mm_storeu_pd(dst+j+2,_mm_set_pd(row[idx[j+3]],row[idx[j+2]]));
                                    }
                                    for (; j<mid; ++j)
                                        dst[j]=row[idx[j]];
                                    for (int j=mid; j<stop; ++j)
                                        dst[j]=.5*row[idx[j]];
                                    std::fill(dst+stop,dst+ld,0.);
                                }
                                k=std::max(k,extent);
                            }
                            if (!k) {
                                // Reflected GGA terms from later bands still add into tmp.
                                if (nc==4) std::fill_n(tmp+i0*B,width*B,0.);
                                continue;
                            }
                            if (width<band)
                                std::fill(tile+width*group*ld,tile+padded_d(width*group)*ld,0.);
                            if (nc==5) {
                                // D = (L + L^T) / 2. Each lower off-diagonal band
                                // occurs twice, each full diagonal band once.
                                // The last band is zero-padded to a complete register tile.
                                density_product<fields>(k,a,tile,ld,tmp);
                                for (int u=0; u<group; ++u) {
                                    double *out=r+u*nc*B;
                                    for (int k=0; k<B; k+=lanes) {
                                        Vec v[5];
                                        for (int c=0; c<5; ++c)
                                            v[c]=loadv(out+c*B+k);
                                        for (int i=0; i<width; ++i) {
                                            int h=(i0+i)*meta_pitch+k, t=(u*width+i)*fields+k;
                                            Vec x=loadv(tmp+t), y=loadv(a+h);
                                            v[0]+=x*y;
                                            Vec tau={};
                                            for (int c=1; c<4; ++c) {
                                                Vec da=loadv(a+h+c*B);
                                                Vec dt=loadv(tmp+t+c*B);
                                                v[c]+=x*da+y*dt;
                                                tau+=da*dt;
                                            }
                                            v[4]+=tau;
                                        }
                                        for (int c=0; c<5; ++c)
                                            storev(out+c*B+k,v[c]);
                                    }
                                }
                            } else {
                                used=(i0+width)*B;
                                int depth=k;
                                for (int i=0; i<width; i+=dc) {
                                    // Later tiles cannot extend beyond their strongest row.
                                    depth=limit(i0+i,depth);
                                    density_product<B>(depth,a,tile+i*ld,ld,tmp+(i0+i)*B);
                                }
                                int left=std::min(i0,k);
                                int last=i0+width;
                                for (int j=0; j<left; j+=dc) {
                                    // A preceding AO can meet only a prefix of this band.
                                    last=limit(j,last);
                                    density_product<B,true>(last-i0,a+i0*B,tile+j,ld,tmp+j*B);
                                }
                            }
                        }
                        if (nc==5) {
                            // Restore the reflected half once per panel. The
                            // kinetic density already includes a factor of 1/2.
                            for (int u=0; u<group; ++u) {
                                double *out=r+u*nc*B;
#pragma omp simd
                                for (int k=0; k<4*B; ++k) out[k]*=2;
                            }
                        } else {
                            // Keep four field reductions in registers across all AOs.
                            for (int g=0; g<B; g+=lanes*dm_rows) {
                                Vec sum[4][dm_rows]={};
                                for (int i=0; i<used; i+=B) {
                                    for (int j=0; j<dm_rows; ++j) {
                                        int h=i+g+j*lanes;
                                        Vec t=loadv(tmp+h);
                                        for (int c=0; c<4; ++c)
                                            sum[c][j]+=t*loadv(a+c*stride+h);
                                    }
                                }
                                for (int c=0; c<4; ++c)
                                    for (int j=0; j<dm_rows; ++j) {
                                        Vec t=sum[c][j];
                                        storev(r+c*B+g+j*lanes,c==0 ? t : t+t);
                                    }
                            }
                        }
                    } else {
                        // GGA retains weighted core AOs for the symmetric product.
                        // For MGGA, include both gradient terms in the four ket
                        // components of a single product over values and gradients.
                        auto weight = [&](const double *ket, double *weighted, int width) {
                            for (int i=0; i<width*B; i+=B) {
                                if (nc==5) {
#pragma omp simd
                                    for (int k=0; k<B; ++k) {
                                        int h=4*i+k, j=i/B*meta_pitch+k;
                                        double x=ket[B+j], y=ket[2*B+j], z=ket[3*B+j];
                                        double v=ket[j], wt=.5*r[4*ng+k];
                                        weighted[h]=r[k]*v+r[ng+k]*x+r[2*ng+k]*y+r[3*ng+k]*z;
                                        weighted[B+h]=wt*x+r[ng+k]*v;
                                        weighted[2*B+h]=wt*y+r[2*ng+k]*v;
                                        weighted[3*B+h]=wt*z+r[3*ng+k]*v;
                                    }
                                } else {
#pragma omp simd
                                    for (int k=0; k<B; ++k) {
                                        int h=i+k;
                                        int t=h+i;
                                        weighted[t+B]=ket[h];
                                        weighted[t]=.5*r[k]*ket[h]+r[ng+k]*ket[stride+h]
                                                   +r[2*ng+k]*ket[2*stride+h]+r[3*ng+k]*ket[3*stride+h];
                                    }
                                }
                            }
                        };
                        if (nc==4) {
                            weight(a,tmp,p);
                            for (int j=0; j<p; j+=mr)
                                transpose_ao(std::min(mr,p-j),B,tmp+2*j*B,bra+(2*j+mr)*B,mr,2*B);
                        }
                        for (int i0=0, width; i0<n; i0+=width) {
                            width=std::min(band,(i0<core ? core : n)-i0);
                            int k=i0<p ? std::min(p,i0+width) : limit(i0,p);
                            if (!k) break;
                            double *block=tile;
                            double *weighted=tmp;
                            if (i0<core)
                                weighted+=i0*2*B;
                            else
                                weight(a+i0*(nc==5 ? meta_pitch : B),weighted,width);
                            int depth=nc==5 ? fields : 2*B;
                            // One padded ket tile, bounded by its first row.
                            std::fill(weighted+width*depth,weighted+cols*depth,0.);
                            if (nc==5) {
                                for (int j=0; j<k; j+=mr)
                                    matrix_tile<fields>(bra+j*fields,mr,weighted,block+j,ldv,k-j);
                            } else {
                                for (int j=0; j<k; j+=mr)
                                    matrix_tile<2*B>(bra+2*j*B,mr,weighted,block+j,ldv,k-j);
                            }
                            for (int i=i0; i<i0+width; ++i) {
                                double *row=v+size_t(idx[i])*nao;
                                end=limit(i,end);
                                int stop=std::min(end,i+1);
                                if (!stop) break;
                                if (shared) omp_set_lock(&locks[idx[i]]);
                                scatter_row(row,idx,block+(i-i0)*ldv,stop,shared);
                                if (shared) omp_unset_lock(&locks[idx[i]]);
                            }
                        }
                    }
                }
            }
        }
    }
    for (auto &lock : locks) omp_destroy_lock(&lock);
}
