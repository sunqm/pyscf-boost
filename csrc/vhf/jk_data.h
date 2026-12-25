// Core ISA-independent data structures, C ABI, and shared helper declarations.
#pragma once

#include "rsh.h"
#include <array>
#include <atomic>
#include <cstdint>
#include <cstddef>
#include <vector>
#include <memory>

namespace jk {

constexpr int kMaxL = 6;
constexpr int kMaxNcart = 28; // (6+1)*(6+2)/2
constexpr int kNumPairClasses = 11; // 0..9 for 0<=lb<=la<=3 (la*(la+1)/2+lb), 10 for max(la,lb)>=4
constexpr double kSqrt2Pi52 = 5.9149671727956128788;  // sqrt(2 * pi^(5/2))
constexpr double k2Pi52 = 34.986836655249724970;      // 2 * pi^(5/2)
constexpr double kSpFac0 = 0.28209479177387814347;    // sqrt(1 / (4*pi))
constexpr double kSpFac1 = 0.48860251190291992159;    // sqrt(3 / (4*pi))

static inline constexpr int ncart(int l) { return (l + 1) * (l + 2) / 2; }
static inline constexpr int nsph(int l) { return 2 * l + 1; }

// Order each pair by decreasing l, then require (la,lb) >= (lc,ld)
// lexicographically. The ten s through f pair classes give 10*11/2
// distinct quartets. Class 10 goes through the separate high-l driver.
extern const int8_t kClassIdTable[4][4][4][4];
extern const uint8_t kClassL[55][4];
extern const uint16_t kClassNeNf[55];
extern const uint16_t kClassNf[55];
extern const uint16_t kClassNabcd[55];

// A group shares primitive pair geometry across nm contracted shell pairs.
// Screening can reject the whole group before fetching member weights.
// prim_off and suf_off index the primitive and suffix-bound streams.
struct alignas(32) GroupHot {
    double shell_bound;
    uint32_t prim_off;
    uint32_t suf_off;
    uint32_t nprim;
    uint16_t nm;
    uint16_t flags; // bit 0: (nm==1 && nprim==1), bit 1: (max(la,lb)>=4), bits 8..15: (la<<4)|lb
    int32_t si;
    int32_t sj;
};
static_assert(sizeof(GroupHot) == 32, "GroupHot must be exactly 32 bytes (2 per cache line)");

struct alignas(64) PrimVec64 {
    double p;
    double g_over_p;
    double px, py, pz;
    double pax, pay, paz; // P - coord_a (valid directly since every group has la >= lb)
};
static_assert(sizeof(PrimVec64) == 64, "PrimVec64 must be 1 cache line");

struct MemberWeight {
    uint16_t im;
    double w;
};

struct ShellInfo {
    int32_t l;
    double coord[3];
};

// Shared-exponent sp sibling metadata
struct SpSibling {
    int32_t g1;        // min(g_s, g_p)
    uint8_t role;      // 0: none, 1: SKIP_BRA (g1), 2: HEAD (g2)
    uint8_t sp_type;   // 0: partner X has l_X=0 (ss+ps), 1: partner X has l_X=1 (sp+pp)
    int32_t sh_s;
    int32_t sh_p;
    int32_t sh_x;
    uint32_t sp_prim_off;
    uint32_t sp_suf_off;
    uint32_t sp_nprim;
};

struct QPartner {
    int32_t group_id;
    int32_t cls;
    double Q;
};
static_assert(sizeof(QPartner) == 16, "QPartner must be 16 bytes");

struct ShellQEdge {
    int32_t sh;
    int32_t pad;
    double Q;
};
static_assert(sizeof(ShellQEdge) == 16, "ShellQEdge must be 16 bytes");

struct KCache {
    int max_roots = 1;
    int32_t nshells = 0;
    int32_t nao = 0;
    int32_t n_groups = 0;
    // Thread-local contraction tables can outlive the optimizer. An address
    // could be reused for a different basis with the same group count.
    uint64_t opt_id = 0;
    bool cart = false;
    bool has_high_l = false;
    bool has_gen_ctr = false;
    double M_contrib = 2.0;

    std::vector<ShellInfo> shells;
    std::vector<int32_t> ao_perm;       // ao_perm[i_int] = i_pyscf
    std::vector<int32_t> shell_ao_off;  // shell_ao_off[s] = int_ao_off
    std::vector<int32_t> shell_nao;     // shell_nao[s]

    std::vector<GroupHot> groups_hot;
    int32_t cls_off[kNumPairClasses + 1] = {};
    std::vector<double> cls_suf_max_b;
    // Per-group centers (A, B) and AB = A - B for member 0 (all members share atom_a, atom_b)
    std::vector<double> group_coord_a; // [n_groups * 3]
    std::vector<double> group_coord_b; // [n_groups * 3]
    std::vector<double> group_ab;      // [n_groups * 3]

    // The flat streams support contiguous SIMD loads across primitive
    // pairs. PrimVec64 keeps the fields of one indexed pair together
    // when SIMD lanes select unrelated pairs. flat_h2p holds 0.5/p.
    std::vector<double> flat_p;
    std::vector<double> flat_px;
    std::vector<double> flat_py;
    std::vector<double> flat_pz;
    std::vector<double> flat_g_over_p;
    std::vector<double> flat_h2p;
    std::vector<PrimVec64> prim_vec64;

    // Cold screening arrays
    std::vector<double> flat_bound;
    std::vector<double> flat_suf_bounds;

    // Static bidirectional CSR QPartner index for certified LinK (Scheme 4) & shell-level Q adjacency
    std::vector<uint32_t> qp_off;       // [nshells + 1]
    std::vector<QPartner> qp_list;      // sorted descending by Q per shell
    std::vector<uint32_t> shq_off;      // [nshells + 1]
    std::vector<ShellQEdge> shq_edges;  // symmetric shell-pair Q_uv sorted descending by Q
    std::vector<double> q_shell_max;    // [nshells] max Q of any group containing shell s
    double q_global_max = 0.0;

    // General contraction member CSR (empty if !has_gen_ctr)
    std::vector<uint32_t> member_offsets; // [n_prim_total + 1]
    std::vector<MemberWeight> member_weights;
    // Per-group member shell pairs (size = sum nm, for groups with nm > 1)
    std::vector<uint32_t> group_mem_off;  // [n_groups + 1]
    std::vector<int32_t> group_mem_si;
    std::vector<int32_t> group_mem_sj;
    // Deduplicated unique shell indices per group (accelerates nm>1 d_factor screening)
    std::vector<uint32_t> group_sh_off;   // [n_groups + 1]
    std::vector<int32_t> group_sh_ids;

    // Precomputed inward-rounded 1/n for primitive trimming
    std::vector<double> inv_int_inward;

    // Shared-exponent sp fusion arrays
    std::vector<SpSibling> sp_sib;
    std::vector<double> sp_p, sp_h2p, sp_px, sp_py, sp_pz;
    std::vector<double> sp_gs, sp_gp;
    std::vector<double> sp_bs, sp_bp;
    std::vector<double> sp_sufs, sp_sufp;
};

struct alignas(64) PaddedLock {
    std::atomic_flag flag = ATOMIC_FLAG_INIT;
    void lock() {
        while (flag.test_and_set(std::memory_order_acquire)) {
#if defined(__x86_64__)
            __builtin_ia32_pause();
#endif
        }
    }
    void unlock() {
        flag.clear(std::memory_order_release);
    }
};

// Cartesian components for orders 0 through 12.
struct CartList {
    uint8_t lx[91], ly[91], lz[91];
    int8_t idx[13][13]; // idx[lx][ly] for fixed l
};
const std::array<CartList, 13>& get_cart_lists();

struct SolidHarmonicsTable {
    // For each (l, sph_idx), sparse list of (cart_idx, coeff)
    std::vector<std::pair<uint8_t, double>> by_sph[7][13];
};

const SolidHarmonicsTable& get_solid_harmonics();

// Shared AVX2 helpers defined in driver_common.cpp and hrr_sph.cpp
KCache* prepare_k_cache(int natm, const int* atm, int nbas, const int* bas,
                            const double* env, bool cart, size_t l2_bytes);

void pair_hrr_general(int la, int lb, int n_cols, const double* AB,
                      const double* in_e, double* out_ab);

// General K contraction (handles cart, l >= 4, diag coincidences, hermi != 1, n_dm > 2)
void contract_k_general(const double* __restrict__ eri,
                        const double* __restrict__ D_int,
                        double* __restrict__ K_out,
                        int nao, int n_dm, int hermi,
                        int oi, int oj, int ok, int ol,
                        int ni, int nj, int nk, int nl,
                        bool diag_ab, bool diag_cd, bool diag_abcd);

// Strip Cartesian K contraction for high-l (4 <= l <= 6) cart mode
void contract_k_strip_cart(const double* __restrict__ strip_eri,
                           const double* __restrict__ D_int,
                           double* __restrict__ K_out,
                           int nao, int n_dm, int hermi,
                           int oi, int oj, int ok, int ol,
                           int ni, int nj, int nk, int nl,
                           int ab0, int n_ab, int ncd_pad,
                           bool diag_ab, bool diag_cd, bool diag_abcd);

// Shared AVX2 spherical HRR & K-contraction tables (55 canonical classes, l <= 3)
using HrrSphFn = void (*)(const double* __restrict__ e0f0,
                          const double* __restrict__ AB,
                          const double* __restrict__ CD,
                          double* __restrict__ sph_out,
                          double* __restrict__ scratch);
using AbcdToSphFn = void (*)(const double* __restrict__ abcd,
                             double* __restrict__ sph_out,
                             double* __restrict__ scratch);

extern const HrrSphFn kHrrSphTable[55];
extern const AbcdToSphFn kAbcdToSphTable[55];

// Entry / exit shared helpers in driver_common.cpp
void gather_dm_and_norms(const KCache& opt, const double* dm, int n_dm, int hermi, int nthreads,
                         double* D_int, std::vector<double>& d_frob,
                         double& max_norm, double& rho_pos);

void calibrate_screening_quotas(const KCache& opt, const std::vector<double>& d_sym,
                                double max_d, double tol, int use_statistical_screening, double rho_pos,
                                int nthreads, double& group_quota_out, double& prim_quota_out);

void finalize_k_regime1(const KCache& opt, int n_dm, int hermi, int nthreads,
                        std::vector<double*>& K_tls_ptrs, double* vk_out);

void finalize_k_regime2(const KCache& opt, int n_dm, int hermi, int nthreads,
                        double* K_global, double* vk_out);

using BuildK = void(const KCache& opt, const double* dm, double* vk,
                    int n_dm, int hermi, double tol, int use_statistical_screening,
                    RangeSeparation op);

} // namespace jk

namespace jk_avx2 { jk::BuildK build_k; }
namespace jk_avx512 { jk::BuildK build_k; }
