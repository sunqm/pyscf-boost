// Core ISA-independent data structures, C ABI, and shared helper declarations.
#pragma once

#include <atomic>
#include <cstdint>
#include <cstddef>
#include <vector>

namespace jk {

constexpr int kMaxL = 6;
constexpr int kMaxNcart = 28; // (6+1)*(6+2)/2
constexpr int kMaxNsph = 13;  // 2*6+1
constexpr int kNumPairClasses = 11; // 0..9 for 0<=lb<=la<=3 (la*(la+1)/2+lb), 10 for max(la,lb)>=4
constexpr int kNumCanonClasses = 55;
constexpr double kSqrt2Pi52 = 5.9149671727956128788;  // sqrt(2 * pi^(5/2))
constexpr double k2Pi52 = 34.986836655249724970;      // 2 * pi^(5/2)
constexpr double kSpFac0 = 0.28209479177387814347;    // sqrt(1 / (4*pi))
constexpr double kSpFac1 = 0.48860251190291992159;    // sqrt(3 / (4*pi))

static inline constexpr int ncart(int l) { return (l + 1) * (l + 2) / 2; }
static inline constexpr int nsph(int l) { return 2 * l + 1; }

// Canonical class ID for l <= 3 (55 classes: la>=lb, lc>=ld, (la+lb,la) >= (lc+ld,lc))
extern const int8_t kClassIdTable[4][4][4][4];
extern const uint8_t kClassL[55][4];
extern const uint16_t kClassNeNf[55];
extern const uint16_t kClassNe[55];
extern const uint16_t kClassNf[55];
extern const uint16_t kClassNabcd[55];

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
    int32_t si;
    int32_t sj;
    double w;
};

struct ShellInfo {
    int32_t atom_id;
    int32_t l;
    int32_t orig_ao_off;
    int32_t int_ao_off;
    int32_t nao; // ncart(l) if cart else nsph(l)
    double coord[3];
};

// Shared-exponent sp sibling metadata (Stage F §9.1)
struct SpSibling {
    int32_t g_partner; // -1 if none
    int32_t g1;        // min(g_s, g_p)
    int32_t g2;        // max(g_s, g_p)
    uint8_t role;      // 0: none, 1: SKIP_BRA (g1), 2: HEAD (g2)
    uint8_t sp_type;   // 0: partner X has l_X=0 (ss+ps), 1: partner X has l_X=1 (sp+pp)
    int32_t sh_s;
    int32_t sh_p;
    int32_t sh_x;
    uint32_t sp_prim_off;
    uint32_t sp_suf_off;
    uint32_t sp_nprim;
    double bound_s;
    double bound_p;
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

struct DirectJKOpt {
    int32_t natm = 0;
    int32_t nshells = 0;
    int32_t nao = 0;
    int32_t n_groups = 0;
    uint64_t opt_id = 0;
    bool cart = false;
    bool has_high_l = false;
    bool has_gen_ctr = false;
    bool sp_fusion_enabled = false;
    bool spatial_sort_enabled = false;
    double M_contrib = 2.0;

    std::vector<ShellInfo> shells;
    std::vector<int32_t> ao_perm;       // ao_perm[i_int] = i_pyscf
    std::vector<int32_t> shell_ao_off;  // shell_ao_off[s] = int_ao_off
    std::vector<int32_t> shell_nao;     // shell_nao[s]
    std::vector<int32_t> tri_row;       // tri_row[s] = s*(s+1)/2

    std::vector<GroupHot> groups_hot;
    int32_t cls_off[kNumPairClasses + 1] = {};
    std::vector<uint8_t> group_cls;
    std::vector<double> cls_suf_max_b;
    // Per-group centers (A, B) and AB = A - B for member 0 (all members share atom_a, atom_b)
    std::vector<double> group_coord_a; // [n_groups * 3]
    std::vector<double> group_coord_b; // [n_groups * 3]
    std::vector<double> group_ab;      // [n_groups * 3]

    // 5 hot SoA primitive-pair streams (40 B/pair) + flat_h2p (0.5/p) + 64B cache-line PrimVec64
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
    std::vector<double> group_suf_b_nm;
    std::vector<double> group_suf_max_b;
    std::vector<uint32_t> group_suf_max_nm;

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

    // Stage F §9.1 shared-exponent sp fusion arrays
    std::vector<SpSibling> sp_sib;
    std::vector<int32_t> sp_outer_guard; // max_{g1 < ig} (g2 + 1)
    std::vector<double> sp_p, sp_h2p, sp_px, sp_py, sp_pz;
    std::vector<double> sp_gs, sp_gp;
    std::vector<double> sp_bs, sp_bp;
    std::vector<double> sp_sufs, sp_sufp;
    std::vector<double> sp_coord_sp; // [n_sp_pairs * 3] (or indexed by group)
    std::vector<double> sp_coord_x;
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

struct JKStats {
    uint64_t surviving_quartets;
    uint64_t q1_flushes;
    uint64_t seg_flushes;
    uint64_t tail_flushes;
    uint64_t sp_flushes;
    uint64_t high_l_calls;
    uint64_t gen_ctr_calls;
    int32_t regime_used;
    int32_t isa_used;
};

// Solid harmonics C^{(l)} for l = 2..6 (with sph_fac(l) already folded into c_rad)
struct SolidHarmonicEntry {
    uint8_t cart_idx;
    uint8_t sph_idx;
    double coeff;
};

struct SolidHarmonicsTable {
    double mat[7][28][13]; // mat[l][cart][sph]
    std::vector<SolidHarmonicEntry> nz[7];
    // For each (l, sph_idx), sparse list of (cart_idx, coeff)
    std::vector<std::pair<uint8_t, double>> by_sph[7][13];
};

const SolidHarmonicsTable& get_solid_harmonics();

// Shared AVX2 helpers defined in driver_common.cpp / generated/hrr_sph.cpp / generated/k_contract_sph.cpp
DirectJKOpt* prepare_vhfopt(int natm, const int* atm, int nbas, const int* bas,
                            int nenv, const double* env, bool cart,
                            size_t l2_bytes, bool enable_sp_fusion, bool enable_spatial_sort);
void destroy_vhfopt(DirectJKOpt* opt);

void pair_hrr_general(int la, int lb, int n_cols, const double* AB,
                      const double* in_e, double* out_ab);
void cart_to_sph_general(int l, int n_outer, int n_inner,
                         const double* in_cart, double* out_sph);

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
using ContractKSphFn = void (*)(const double* __restrict__ eri,
                                const double* __restrict__ D_int,
                                double* __restrict__ K_out,
                                int nao, int n_dm, int hermi,
                                int oi, int oj, int ok, int ol,
                                bool diag_ab, bool diag_cd, bool diag_abcd);

extern const HrrSphFn kHrrSphTable[55];
extern const AbcdToSphFn kAbcdToSphTable[55];
extern const ContractKSphFn kContractKSphTable[55];

// Entry / exit shared helpers in driver_common.cpp
void gather_dm_and_norms(const DirectJKOpt& opt, const double* dm, int n_dm, int hermi,
                         std::vector<double>& D_int, std::vector<double>& d_frob,
                         double& W_max, double& rho_pos);

void calibrate_screening_quotas(const DirectJKOpt& opt, const std::vector<double>& d_frob,
                                int hermi, double tol, int screening_mode, double rho_pos,
                                int nthreads, double& group_quota_out, double& prim_quota_out);

void finalize_k_regime1(const DirectJKOpt& opt, int n_dm, int hermi, int nthreads,
                        std::vector<double*>& K_tls_ptrs, double* vk_out);

void finalize_k_regime2(const DirectJKOpt& opt, int n_dm, int hermi, int nthreads,
                        double* K_global, double* vk_out);

// Backend entry points (defined in driver_avx2.cpp and driver_avx512.cpp)
int run_build_k_avx2(const DirectJKOpt& opt, const double* dm, double* vk,
                     int n_dm, int nao, int hermi, double tol, int screening_mode,
                     int nthreads, int regime_override, JKStats* stats);
int run_build_k_avx512(const DirectJKOpt& opt, const double* dm, double* vk,
                       int n_dm, int nao, int hermi, double tol, int screening_mode,
                       int nthreads, int regime_override, JKStats* stats);

} // namespace jk
