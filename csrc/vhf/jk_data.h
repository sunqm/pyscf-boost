// Exchange data structures and helpers shared by the AVX2 and AVX-512 drivers.
#pragma once

#include "rsh.h"
#include <array>
#include <atomic>
#include <cstdint>
#include <cmath>
#include <cstddef>
#include <vector>
#include <memory>

namespace jk {

constexpr int kMaxL = 6;
constexpr int kMaxNcart = 28; // (6+1)*(6+2)/2
constexpr int kNumPairClasses = 11;
constexpr double kSqrt2Pi52 = 5.9149671727956128788;  // sqrt(2 * pi^(5/2))
constexpr double k2Pi52 = 34.986836655249724970;      // 2 * pi^(5/2)
constexpr double kSpFac0 = 0.28209479177387814347;    // sqrt(1 / (4*pi))
constexpr double kSpFac1 = 0.48860251190291992159;    // sqrt(3 / (4*pi))

static inline constexpr int ncart(int l) { return (l + 1) * (l + 2) / 2; }
static inline constexpr int nsph(int l) { return 2 * l + 1; }

// In (ab|cd), cls_p identifies the bra shell pair (ab) and cls_q the ket
// pair (cd). Order each pair by decreasing angular momentum. For s through f,
// cls_p = la*(la+1)/2 + lb and cls_q = lc*(lc+1)/2 + ld.
//
//   Pair class    0   1   2   3   4   5   6   7   8   9
//   Shell pair   ss  ps  pp  ds  dp  dd  fs  fp  fd  ff
//
// Bra-ket symmetry lets us require cls_p >= cls_q. This gives 10*11/2 = 55
// quartet classes, numbered by cid = cls_p*(cls_p+1)/2 + cls_q.
// For example, (dp|ps) has cls_p = 4, cls_q = 1 and cid = 11.
// kClassIdTable maps (la,lb,lc,ld) to cid and kClassL gives the reverse
// mapping. Quartets with the same cid use the same specialized integral
// kernel and can share a SIMD batch.
//
// Pair class 10 combines all pairs containing g, h or i. Their angular
// momenta vary, so the driver uses the general Rys path (cid = -1).
extern const int8_t kClassIdTable[4][4][4][4];
extern const uint8_t kClassL[55][4];

// Before horizontal recurrence (HRR), (e0|f0) has Cartesian orders
// e = la..la+lb and f = lc..lc+ld. Ne and Nf sum ncart over these ranges.
extern const uint16_t kClassNeNf[55];   // Elements in the (e0|f0) block.
extern const uint16_t kClassNf[55];     // Ket dimension of that block.
extern const uint16_t kClassNabcd[55];  // Cartesian elements in (ab|cd) after HRR.

// A member is one contracted shell pair. Members of a group share centers
// A and B, angular momenta la >= lb and a list of primitive pairs. Only
// their contraction weights differ, so they can reuse primitive integrals.
//
// Q bounds sqrt((mu nu|mu nu)) over all contracted AO pairs in the group.
// The product of two groups' Q values bounds their full Coulomb integrals.
// The driver can thus screen whole groups using these 32-byte records
// before loading any primitive data.
//
//   flags bits    Meaning
//        0        nm == 1 and nprim == 1
//        1        la >= 4 (pair class 10)
//      8..11      lb
//     12..15      la
struct alignas(32) GroupHot {
    double shell_bound;  // Schwarz bound Q for the group.
    uint32_t prim_off;   // First primitive pair in the flat arrays and prim_vec64.
    uint32_t suf_off;    // First of nprim + 1 entries in flat_suf_bounds.
    uint32_t nprim;      // Stored primitive pairs, in decreasing order of flat_bound.
    uint16_t nm;         // Number of contracted shell pairs sharing those primitives.
    uint16_t flags;      // Packed properties listed above.
    int32_t si;          // Internal shell index on A for member 0.
    int32_t sj;          // Internal shell index on B for member 0.
};
static_assert(sizeof(GroupHot) == 32, "GroupHot must be exactly 32 bytes (2 per cache line)");

// Gaussian product center and overlap factor before contraction weights.
// The K builder reuses rab2 for all primitive pairs in a shell group.
inline double gaussian_product(double* center, const double* a, const double* b,
                               double ai, double aj, double inv_p, double rab2) {
    for (int x = 0; x < 3; ++x)
        center[x] = (ai*a[x] + aj*b[x])*inv_p;
    return rab2 == 0. ? 1. : std::exp(-ai*aj*rab2*inv_p);
}

// One primitive pair with exponents alpha and beta on A and B. For nm == 1
// g_over_p also includes the member's signed contraction weight.
struct alignas(64) PrimVec64 {
    double p;              // alpha + beta
    double g_over_p;       // kSqrt2Pi52 * exp(-alpha*beta*|A-B|^2/p) / p
    double px, py, pz;     // Gaussian product center P = (alpha*A + beta*B) / p
    double pax, pay, paz;  // P - A
};
static_assert(sizeof(PrimVec64) == 64, "PrimVec64 must be 1 cache line");

// For nm > 1, store only the members to which a primitive pair contributes.
// For example, weights (0.4, 0, -0.2) give records (0, 0.4) and (2, -0.2).
// Normally w is the product of the two contraction coefficients. When
// equivalent pairs (ia,ib) and (ib,ia) on the same center are folded
// together, w is the sum of their products.
struct MemberWeight {
    uint16_t im;  // Local member index in [0, nm).
    double w;     // Signed contraction weight for this primitive pair and member.
};

// Each contraction column of a PySCF basis shell becomes one internal shell.
struct ShellInfo {
    int32_t l;        // Angular momentum shared by all AOs in the shell.
    double coord[3];  // Shell center in Bohr.
};

// In a spherical basis, s and p shells on the same atom can share exponents.
// With a common partner X, (s,X) and (p,X) then share Gaussian product
// centers and exponents. For a common ket, the fused kernel computes the
// Boys values once and applies the s and p contraction weights separately.
//
// prepare_k_cache matches the primitives once and records one role per group
// in KCache::sp_sib. This lets GroupHot stay at 32 bytes.
//
//   role   group      Work as a bra
//     0    unpaired   Process normally.
//     1    (s,X)      Process only its own diagonal here.
//     2    (p,X)      Also handle (s,X) for ket groups below g1. Fuse the
//                     two quartets when both survive screening and are eligible.
//
// Only the head stores the remaining metadata.
struct SpSibling {
    int32_t g1;            // Group index of (s,X), the lower of the two indices.
    uint8_t role;          // 0 unpaired, 1 skip off-diagonal bra work, 2 head.
    uint8_t sp_type;       // Angular momentum of X. 0 gives ss+ps, 1 gives ps+pp.
    int32_t sh_s;          // Internal shell index of the shared-exponent s shell.
    int32_t sh_p;          // Internal shell index of its p sibling.
    int32_t sh_x;          // Internal shell index of the common partner X.
    uint32_t sp_prim_off;  // Offset into the primitive geometry, weights and bounds.
    uint32_t sp_suf_off;   // Offset into sp_sufs and sp_sufp (sp_nprim + 1 each).
    uint32_t sp_nprim;     // Number of matched primitive pairs in each group.
};

// LinK follows a surviving density block to shell u, then scans row u of
// qp_list for candidate ket groups. Each group containing u appears once,
// even if several of its members contain u.
struct QPartner {
    int32_t group_id;  // Index in KCache::groups_hot.
    int32_t cls;       // Pair class used to batch the surviving candidates.
    double Q;          // Group's shell_bound, used to stop the scan early.
};
static_assert(sizeof(QPartner) == 16, "QPartner must be 16 bytes");

// Screening quota calibration needs the density norm for each partner shell.
// A group with members (u,v) and (u,w) gives one QPartner in row u but
// two ShellQEdge entries, one for v and one for w, both with the group's Q.
struct ShellQEdge {
    int32_t sh;   // Partner shell v in row u. Off-diagonal pairs occur in both rows.
    int32_t pad;  // Unused padding to align Q.
    double Q;     // Group bound shared by all its contracted shell pairs.
};
static_assert(sizeof(ShellQEdge) == 16, "ShellQEdge must be 16 bytes");

// KCache holds the basis and geometry data needed to build the exchange
// matrix K. The first get_k call on a VHFOpt creates it via prepare_k_cache.
// All workers share it read-only across SCF iterations and choices of range
// separation. Each build computes its own density norms, screening thresholds
// and K matrix. A change of geometry or basis requires a new cache.
//
// groups_hot connects the two stages of a build. Screening selects pairs
// of groups using their Schwarz bounds and the current density. The integral
// kernels then use each group's primitive pairs and contraction weights to
// form integrals for its members, whose shell indices locate the AO blocks.
struct KCache {
    int max_roots = 1;     // Maximum Rys order, 2*max(l) + 1 for four equal shells.
    int32_t nshells = 0;   // Internal shells after splitting contraction columns.
    int32_t nao = 0;       // Dimension of each density and exchange matrix.
    int32_t n_groups = 0;  // Shell-pair groups with at least one stored primitive pair.
    // Identify this cache by a unique ID because thread-local contraction
    // tables can outlive it and a new cache may reuse its address.
    uint64_t opt_id = 0;
    bool cart = false;         // Cartesian AOs if true, real spherical AOs otherwise.
    bool has_high_l = false;   // At least one shell has l >= 4.
    bool has_gen_ctr = false;  // At least one group has nm > 1.
    // Let d be the largest partner count of any shell after initial screening.
    // max(2, 2*d*d) estimates how many terms contribute to a K element.
    // The search for a quartet cutoff starts at tol_q / M_contrib.
    double M_contrib = 2.0;

    // Shells follow the spatial Morton order of their atoms for locality.
    // ao_perm gathers the density into this order and scatters K back to PySCF.
    std::vector<ShellInfo> shells;
    std::vector<int32_t> ao_perm;       // Internal AO index -> PySCF AO index.
    std::vector<int32_t> shell_ao_off;  // First internal AO of each shell.
    std::vector<int32_t> shell_nao;     // ncart(l) or nsph(l) AOs per shell.

    // Pair class c occupies the range [cls_off[c], cls_off[c+1]) in groups_hot.
    // cls_suf_max_b[g] is the largest shell bound from g to the end of its
    // class, allowing screening to skip the remaining ket groups in one step.
    std::vector<GroupHot> groups_hot;
    int32_t cls_off[kNumPairClasses + 1] = {};
    std::vector<double> cls_suf_max_b;

    // Each group g stores an xyz triple at offset 3*g in each array.
    std::vector<double> group_coord_a;  // Center A in Bohr.
    std::vector<double> group_coord_b;  // Center B in Bohr.
    std::vector<double> group_ab;       // A - B for horizontal recurrence.

    // The flat streams support contiguous SIMD loads across primitive
    // pairs. PrimVec64 keeps the fields of one indexed pair together
    // when SIMD lanes select unrelated pairs. flat_h2p holds 0.5/p.
    // Eight padding entries allow a full AVX-512 load at the end.
    std::vector<double> flat_p;
    std::vector<double> flat_px;
    std::vector<double> flat_py;
    std::vector<double> flat_pz;
    std::vector<double> flat_g_over_p;
    std::vector<double> flat_h2p;
    std::vector<PrimVec64> prim_vec64;

    // Primitive pair k in a group has a Schwarz bound at prim_off + k that
    // includes the largest absolute member weight. At suf_off + k the
    // upward-rounded sum over [k, nprim) bounds the whole tail, so trimming
    // can skip it in one test. The extra entry at k == nprim is zero.
    std::vector<double> flat_bound;
    std::vector<double> flat_suf_bounds;

    // Each index has nshells + 1 offsets. Row u spans [off[u], off[u+1])
    // in decreasing Q order, so a scan can stop at the first Q <= cutoff.
    std::vector<uint32_t> qp_off;       // Row offsets into qp_list.
    std::vector<QPartner> qp_list;      // Shell -> groups for sparse LinK traversal.
    std::vector<uint32_t> shq_off;      // Row offsets into shq_edges.
    std::vector<ShellQEdge> shq_edges;  // Shell -> partner shells for quota calibration.
    std::vector<double> q_shell_max;    // Per-shell maximum Q for density screening.
    double q_global_max = 0.0;          // Largest Q over all groups.

    // For primitive pair i = prim_off + k, the nonzero weights occupy
    // [member_offsets[i], member_offsets[i+1]) in member_weights. Groups
    // with nm == 1 have empty rows because g_over_p includes the weight.
    // Both arrays are omitted if every group has nm == 1.
    std::vector<uint32_t> member_offsets; // [n_prim_total + 1]
    std::vector<MemberWeight> member_weights;

    // For every group g, member im maps to the shell pair (si, sj) at
    // index group_mem_off[g] + im, including member 0 in single-member groups.
    std::vector<uint32_t> group_mem_off;  // [n_groups + 1]
    std::vector<int32_t> group_mem_si;
    std::vector<int32_t> group_mem_sj;

    // Screening needs only the distinct shells in either position of the
    // group's pairs. Repeated shells would revisit the same density blocks.
    std::vector<uint32_t> group_sh_off;   // [n_groups + 1]
    std::vector<int32_t> group_sh_ids;

    // Split the remaining trimming quota over n primitive rows. The small
    // margin in (1 - 1e-11) / n keeps rounding from increasing the quota.
    std::vector<double> inv_int_inward;

    // Matched s and p pairs share geometry in decreasing max(bs, bp) order.
    // Separate weights and bounds let the fused kernel screen each sibling.
    std::vector<SpSibling> sp_sib;
    std::vector<double> sp_p, sp_h2p, sp_px, sp_py, sp_pz;
    std::vector<double> sp_gs, sp_gp;      // Weighted g_over_p for (s,X) and (p,X).
    std::vector<double> sp_bs, sp_bp;      // Bounds for individual primitive pairs.
    std::vector<double> sp_sufs, sp_sufp;  // Corresponding suffix sums.
};

// Workers lock tiles when flushing updates to shared K. A cache line per
// lock prevents false sharing between workers taking different locks.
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

// Before HRR, one center can carry both shells' angular momenta, giving up
// to ncart(6 + 6) = 91 components. Order by decreasing lx, then ly.
struct CartList {
    uint8_t lx[91], ly[91], lz[91];
    int8_t idx[13][13]; // Inverse map from (lx, ly), or -1 if lx + ly > l.

    std::array<int, 3> powers(int i) const { return {lx[i], ly[i], lz[i]}; }
};
const std::array<CartList, 13>& get_cart_lists();

// Sparse Cartesian-to-real-spherical transform through i shells (l = 6).
// by_sph[l][m] lists the Cartesian components and coefficients for the
// m-th spherical AO in the shell, with 0 <= m < 2*l + 1.
struct SolidHarmonicsTable {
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

void finalize_private_k(const KCache& opt, int n_dm, int hermi, int nthreads,
                        std::vector<double*>& K_tls_ptrs, double* vk_out);

void finalize_shared_k(const KCache& opt, int n_dm, int hermi, int nthreads,
                       double* K_global, double* vk_out);

using BuildK = void(const KCache& opt, const double* dm, double* vk,
                    int n_dm, int hermi, double tol, int use_statistical_screening,
                    RangeSeparation op);

} // namespace jk

namespace jk_avx2 { jk::BuildK build_k; }
namespace jk_avx512 { jk::BuildK build_k; }
