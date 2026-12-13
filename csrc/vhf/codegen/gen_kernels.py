#!/usr/bin/env python3
"""
Code generator for pyscf-boost dual-ISA direct K engine (l <= 3 specialized).
Emits:
  - generated/pair_hrr_avx2.h      (unrolled AVX2 pair HRR DAGs for l <= 3, included by hrr_sph.cpp)
  - generated/pair_hrr_vec.h       (unrolled ISA-agnostic Vec pair HRR DAGs, included by post_vrr_isa.h)
  - generated/hgp_avx2.cpp         (AVX2 SSA/chunked HGP Method 1 OS VRR kernels for table-selected H entries)
  - generated/hgp_avx512.cpp       (AVX-512 SSA HGP Method 1 OS VRR kernels for table-selected H entries)
  - generated/rys_avx2_0.cpp, _1.cpp     (AVX2 CSR YZ_row & fused 1D-HRR constant-offset Rys kernels)
  - generated/rys_avx512_0.cpp, _1.cpp   (AVX-512 CSR YZ_row & fused 1D-HRR constant-offset Rys kernels)
  - generated/sp_avx2.cpp, sp_avx512.cpp (Register-resident Boys + OS VRR 6 fused sp kernels)
"""
import os

# 55 canonical l <= 3 classes (la >= lb, lc >= ld, (la,lb) >= (lc,ld))
CLASSES = [
    (0,0,0,0),
    (1,0,0,0), (1,0,1,0),
    (1,1,0,0), (1,1,1,0), (1,1,1,1),
    (2,0,0,0), (2,0,1,0), (2,0,1,1), (2,0,2,0),
    (2,1,0,0), (2,1,1,0), (2,1,1,1), (2,1,2,0), (2,1,2,1),
    (2,2,0,0), (2,2,1,0), (2,2,1,1), (2,2,2,0), (2,2,2,1), (2,2,2,2),
    (3,0,0,0), (3,0,1,0), (3,0,1,1), (3,0,2,0), (3,0,2,1), (3,0,2,2), (3,0,3,0),
    (3,1,0,0), (3,1,1,0), (3,1,1,1), (3,1,2,0), (3,1,2,1), (3,1,2,2), (3,1,3,0), (3,1,3,1),
    (3,2,0,0), (3,2,1,0), (3,2,1,1), (3,2,2,0), (3,2,2,1), (3,2,2,2), (3,2,3,0), (3,2,3,1), (3,2,3,2),
    (3,3,0,0), (3,3,1,0), (3,3,1,1), (3,3,2,0), (3,3,2,1), (3,3,2,2), (3,3,3,0), (3,3,3,1), (3,3,3,2), (3,3,3,3),
]

# Explicit 55-class (q1, acc, ev) dispatch table from pyscf-direct-jk-guide.md §4.1
TABLE_AVX2 = [
    'RHH','RHH','RHH','HHH','HHH','RHH','RHH','RHH','RHH','RHH',
    'HHH','HHH','RHH','RHH','RRH','HHH','HHH','RRH','RHH','RRR',
    'RRR','RHH','HHH','RHH','RHH','RHH','RRH','RHH','HHH','HHH',
    'RHH','RHH','RRH','RRR','RRH','RRR','HHH','HHH','RRH','RRR',
    'RRR','RRR','RRR','RRR','RRR','HHH','RHH','RRR','RRR','RRR',
    'RRR','RRR','RRR','RRR','RRR',
]

TABLE_AVX512 = [
    'HHH','RHH','RHH','RHH','RHH','RHH','RHH','RHH','RHH','RHH',
    'HHH','HHH','RHH','HHH','RRR','HHH','RHH','RHR','RRR','RRR',
    'RRR','RHH','RHH','RHH','RHH','HHR','RRR','RHR','HHH','RHH',
    'RHR','RHH','RRR','RRR','RRR','RRR','HHH','RHH','RRR','RRR',
    'RRR','RRR','RRR','RRR','RRR','HHH','RHH','RRR','RRR','RRR',
    'RRR','RRR','RRR','RRR','RRR',
]

assert len(CLASSES) == 55 and len(TABLE_AVX2) == 55 and len(TABLE_AVX512) == 55
assert sum(s[0] == 'H' for s in TABLE_AVX2) == 12
assert sum(s[1] == 'H' for s in TABLE_AVX2) == 31
assert sum(s[2] == 'H' for s in TABLE_AVX2) == 37
assert sum(s[0] == 'H' for s in TABLE_AVX512) == 9
assert sum(s[1] == 'H' for s in TABLE_AVX512) == 31
assert sum(s[2] == 'H' for s in TABLE_AVX512) == 27


def cart_comps(l):
    out = []
    for lx in range(l, -1, -1):
        for ly in range(l - lx, -1, -1):
            out.append((lx, ly, l - lx - ly))
    return out


def ncart(l):
    return (l + 1) * (l + 2) // 2


def nsph(l):
    return 2 * l + 1


def e_list(la, lb):
    out = []
    for L in range(la, la + lb + 1):
        out.extend(cart_comps(L))
    return out


def tag_of(cls):
    return f"{cls[0]}{cls[1]}{cls[2]}{cls[3]}"


# ==============================================================================
# 1. Shared Pair HRR DAG Builder & AVX2 Pair HRR Header (generated/pair_hrr_avx2.h)
# ==============================================================================
def build_pair_hrr_steps(la, lb):
    Lmax = la + lb
    slots = {}
    next_slot = 0
    for L in range(la, Lmax + 1):
        for ia, _ in enumerate(cart_comps(L)):
            slots[(L, 0, ia, 0)] = next_slot
            next_slot += 1
    in_size = next_slot
    steps = []
    for b_cur in range(lb):
        b_next = b_cur + 1
        c_bcur = cart_comps(b_cur)
        c_bnext = cart_comps(b_next)
        for L in range(la, Lmax - b_next + 1):
            c_L = cart_comps(L)
            c_L1 = cart_comps(L + 1)
            for ia, (ax, ay, az) in enumerate(c_L):
                for ib, (bx, by, bz) in enumerate(c_bnext):
                    if bx > 0:
                        axis = 0
                        ib_p = c_bcur.index((bx - 1, by, bz))
                        ia_p = c_L1.index((ax + 1, ay, az))
                    elif by > 0:
                        axis = 1
                        ib_p = c_bcur.index((bx, by - 1, bz))
                        ia_p = c_L1.index((ax, ay + 1, az))
                    else:
                        axis = 2
                        ib_p = c_bcur.index((bx, by, bz - 1))
                        ia_p = c_L1.index((ax, ay, az + 1))
                    p_slot = slots[(L + 1, b_cur, ia_p, ib_p)]
                    s_slot = slots[(L, b_cur, ia, ib_p)]
                    dst_slot = next_slot
                    next_slot += 1
                    slots[(L, b_next, ia, ib)] = dst_slot
                    steps.append((dst_slot, p_slot, s_slot, axis))
    out_slots = [slots[(la, lb, ia, ib)] for ia in range(ncart(la)) for ib in range(ncart(lb))]
    return in_size, next_slot, out_slots, steps


def gen_pair_hrr_avx2_hdr(out_path):
    """Emit unrolled AVX2 pair HRR kernels (included inside hrr_sph.cpp)."""
    lines = []
    w = lines.append
    w("// Auto-generated by gen_kernels.py — Unrolled AVX2 pair HRR DAGs (included inside hrr_sph.cpp)")
    w("#pragma once")
    w("")
    for la, lb in [(1,1),(2,1),(2,2),(3,1),(3,2),(3,3)]:
        in_sz, tot_sz, out_slots, steps = build_pair_hrr_steps(la, lb)
        out_sz = len(out_slots)
        tag = f"{la}{lb}"

        w(f"static inline void pair_hrr_1row_{tag}(const double* __restrict__ in, const double* __restrict__ AB, double* __restrict__ out) {{")
        w(f"    double t[{tot_sz}];")
        w("    const double ab0 = AB[0], ab1 = AB[1], ab2 = AB[2];")
        for i in range(in_sz):
            w(f"    t[{i}] = in[{i}];")
        for dst, ps, ss, ax in steps:
            w(f"    t[{dst}] = std::fma(ab{ax}, t[{ss}], t[{ps}]);")
        for idx, sl in enumerate(out_slots):
            w(f"    out[{idx}] = t[{sl}];")
        w("}")
        w("")

        w(f"__attribute__((noinline)) static void pair_hrr_cols_{tag}(const double* __restrict__ in, const double* __restrict__ AB, double* __restrict__ out, int n_cols) {{")
        w("    const __m256d vab0 = _mm256_set1_pd(AB[0]);")
        w("    const __m256d vab1 = _mm256_set1_pd(AB[1]);")
        w("    const __m256d vab2 = _mm256_set1_pd(AB[2]);")
        w("    int c = 0;")
        w("    for (; c + 4 <= n_cols; c += 4) {")
        w(f"        __m256d t[{tot_sz}];")
        for i in range(in_sz):
            w(f"        t[{i}] = _mm256_loadu_pd(in + {i} * n_cols + c);")
        for dst, ps, ss, ax in steps:
            w(f"        t[{dst}] = _mm256_fmadd_pd(vab{ax}, t[{ss}], t[{ps}]);")
        for idx, sl in enumerate(out_slots):
            w(f"        _mm256_storeu_pd(out + {idx} * n_cols + c, t[{sl}]);")
        w("    }")
        w("    const double ab0 = AB[0], ab1 = AB[1], ab2 = AB[2];")
        w("    for (; c < n_cols; ++c) {")
        w(f"        double t[{tot_sz}];")
        for i in range(in_sz):
            w(f"        t[{i}] = in[{i} * n_cols + c];")
        for dst, ps, ss, ax in steps:
            w(f"        t[{dst}] = std::fma(ab{ax}, t[{ss}], t[{ps}]);")
        for idx, sl in enumerate(out_slots):
            w(f"        out[{idx} * n_cols + c] = t[{sl}];")
        w("    }")
        w("}")
        w("")

        w(f"__attribute__((noinline)) static void pair_hrr_rows_{tag}(const double* __restrict__ in, const double* __restrict__ CD, double* __restrict__ out, int n_rows) {{")
        w("    const __m256d vcd0 = _mm256_set1_pd(CD[0]);")
        w("    const __m256d vcd1 = _mm256_set1_pd(CD[1]);")
        w("    const __m256d vcd2 = _mm256_set1_pd(CD[2]);")
        w("    int r = 0;")
        w("    for (; r + 4 <= n_rows; r += 4) {")
        w(f"        __m256d t[{tot_sz}];")
        w(f"        const double* r0 = in + (r + 0) * {in_sz};")
        w(f"        const double* r1 = in + (r + 1) * {in_sz};")
        w(f"        const double* r2 = in + (r + 2) * {in_sz};")
        w(f"        const double* r3 = in + (r + 3) * {in_sz};")
        for i in range(0, in_sz - 3, 4):
            w(f"        {{ __m256d x0 = _mm256_loadu_pd(r0 + {i}), x1 = _mm256_loadu_pd(r1 + {i}), x2 = _mm256_loadu_pd(r2 + {i}), x3 = _mm256_loadu_pd(r3 + {i});")
            w(f"          transpose4x4(x0, x1, x2, x3); t[{i}]=x0; t[{i+1}]=x1; t[{i+2}]=x2; t[{i+3}]=x3; }}")
        for i in range((in_sz // 4) * 4, in_sz):
            w(f"        t[{i}] = _mm256_set_pd(r3[{i}], r2[{i}], r1[{i}], r0[{i}]);")
        for dst, ps, ss, ax in steps:
            w(f"        t[{dst}] = _mm256_fmadd_pd(vcd{ax}, t[{ss}], t[{ps}]);")
        w(f"        double* o0 = out + (r + 0) * {out_sz};")
        w(f"        double* o1 = out + (r + 1) * {out_sz};")
        w(f"        double* o2 = out + (r + 2) * {out_sz};")
        w(f"        double* o3 = out + (r + 3) * {out_sz};")
        for i in range(0, out_sz - 3, 4):
            w(f"        {{ __m256d y0 = t[{out_slots[i]}], y1 = t[{out_slots[i+1]}], y2 = t[{out_slots[i+2]}], y3 = t[{out_slots[i+3]}];")
            w(f"          transpose4x4(y0, y1, y2, y3);")
            w(f"          _mm256_storeu_pd(o0 + {i}, y0); _mm256_storeu_pd(o1 + {i}, y1); _mm256_storeu_pd(o2 + {i}, y2); _mm256_storeu_pd(o3 + {i}, y3); }}")
        for i in range((out_sz // 4) * 4, out_sz):
            w(f"        {{ alignas(32) double tmp4[4]; _mm256_store_pd(tmp4, t[{out_slots[i]}]);")
            w(f"          o0[{i}] = tmp4[0]; o1[{i}] = tmp4[1]; o2[{i}] = tmp4[2]; o3[{i}] = tmp4[3]; }}")
        w("    }")
        w("    for (; r < n_rows; ++r) {")
        w(f"        pair_hrr_1row_{tag}(in + r * {in_sz}, CD, out + r * {out_sz});")
        w("    }")
        w("}")
        w("")
    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")


# ==============================================================================
# 4. SSA + Chunked HGP Method 1 OS VRR Generator (hgp_avx2.cpp / hgp_avx512.cpp)
# ==============================================================================
def pick_vrr_axis(e):
    # Prefer axis with e[i] == 1 to avoid the 4-term h2p recurrence!
    return min(((1 if e[i] >= 2 else 0, e[i]), i) for i in (2, 1, 0) if e[i] > 0)[1]


def pick_trr_axis(e, f):
    # Prefer axis with f[i] == 1 and e[i] == 0 to avoid both h2q and h2pq terms!
    return min(
        ((4 * (1 if f[i] >= 2 else 0) + 2 * (1 if e[i] >= 1 else 0), -f[i], e[i]), i)
        for i in (2, 1, 0) if f[i] > 0
    )[1]


def build_os_vrr_dag(la, lb, lc, ld):
    """Build minimal backward-reachable SSA DAG for [e, 0 | f, 0]^0 via Method 1 OS VRR."""
    e_comps = e_list(la, lb)
    f_comps = e_list(lc, ld)
    targets = [(e, f, 0) for e in e_comps for f in f_comps]

    done = {}
    nodes = []  # (var_name, kind, args)

    def visit(state):
        if state in done:
            return done[state]
        e, f, m = state
        if f[0] + f[1] + f[2] > 0:
            ax = pick_trr_axis(e, f)
            f1 = list(f); f1[ax] -= 1; f1 = tuple(f1)
            t0 = visit((e, f1, m))
            t1 = visit((e, f1, m + 1))
            kf = f1[ax]
            ke = e[ax]
            t2 = t3 = t4 = None
            if kf > 0:
                f2 = list(f1); f2[ax] -= 1; f2 = tuple(f2)
                t2 = visit((e, f2, m))
                t3 = visit((e, f2, m + 1))
            if ke > 0:
                e1 = list(e); e1[ax] -= 1; e1 = tuple(e1)
                t4 = visit((e1, f1, m + 1))
            vname = f"n{len(nodes)}"
            nodes.append((vname, "ket", (ax, kf, ke, t0, t1, t2, t3, t4)))
        elif e[0] + e[1] + e[2] > 0:
            ax = pick_vrr_axis(e)
            e1 = list(e); e1[ax] -= 1; e1 = tuple(e1)
            v0 = visit((e1, f, m))
            v1 = visit((e1, f, m + 1))
            ke = e1[ax]
            v2 = v3 = None
            if ke > 0:
                e2 = list(e1); e2[ax] -= 1; e2 = tuple(e2)
                v2 = visit((e2, f, m))
                v3 = visit((e2, f, m + 1))
            vname = f"n{len(nodes)}"
            nodes.append((vname, "bra", (ax, ke, v0, v1, v2, v3)))
        else:
            vname = f"n{len(nodes)}"
            nodes.append((vname, "base", (m,)))
        done[state] = vname
        return vname

    out_vars = [visit(t) for t in targets]
    return nodes, out_vars


def hgp_node_deps_and_consts(kind, args):
    if kind == "base":
        return [], set()
    if kind == "bra":
        ax, ke, v0, v1, v2, v3 = args
        deps = [v0, v1]
        cs = {f"pa{ax}", f"wp{ax}"}
        if ke > 0:
            deps.extend([v2, v3])
            cs.add("rp")
            cs.add("h2p" if ke == 1 else f"hp{ke}")
        return deps, cs
    ax, kf, ke, t0, t1, t2, t3, t4 = args
    deps = [t0, t1]
    cs = {f"qc{ax}", f"wq{ax}"}
    if kf > 0:
        deps.extend([t2, t3])
        cs.add("rq")
        cs.add("h2q" if kf == 1 else f"hq{kf}")
    if ke > 0:
        deps.append(t4)
        cs.add("h2pq" if ke == 1 else f"hpq{ke}")
    return deps, cs


def hgp_format_expr(kind, args, resolve):
    if kind == "base":
        (m,) = args
        return f"F[{m}]"
    if kind == "bra":
        ax, ke, v0, v1, v2, v3 = args
        r0, r1 = resolve(v0), resolve(v1)
        expr = f"v_fmadd(pa{ax}, {r0}, v_mul(wp{ax}, {r1}))"
        if ke > 0:
            r2, r3 = resolve(v2), resolve(v3)
            hk = "h2p" if ke == 1 else f"hp{ke}"
            expr = f"v_fmadd({hk}, v_fnmadd(rp, {r3}, {r2}), {expr})"
        return expr
    ax, kf, ke, t0, t1, t2, t3, t4 = args
    r0, r1 = resolve(t0), resolve(t1)
    expr = f"v_fmadd(qc{ax}, {r0}, v_mul(wq{ax}, {r1}))"
    if kf > 0:
        r2, r3 = resolve(t2), resolve(t3)
        hk = "h2q" if kf == 1 else f"hq{kf}"
        expr = f"v_fmadd({hk}, v_fnmadd(rq, {r3}, {r2}), {expr})"
    if ke > 0:
        r4 = resolve(t4)
        hk = "h2pq" if ke == 1 else f"hpq{ke}"
        expr = f"v_fmadd({hk}, {r4}, {expr})"
    return expr


def gen_hgp_tu(out_path, width):
    ns = "jk_avx2" if width == 4 else "jk_avx512"
    table = TABLE_AVX2 if width == 4 else TABLE_AVX512
    CHUNK_THRESHOLD = 180 if width == 4 else 300
    CHUNK_SZ = 180 if width == 4 else 260

    lines = []
    w = lines.append
    w(f"// Auto-generated by gen_kernels.py — SSA/Chunked HGP Method 1 OS VRR ({ns}, W={width})")
    w(f"#define JK_SIMD_WIDTH {width}")
    w('#include "../special_simd.h"')
    w('#include "../kernels_isa.h"')
    w("")
    w(f"namespace {ns} {{")
    w("")

    all_ctx_fields = [
        "rp", "rq",
        "pa0", "pa1", "pa2", "wp0", "wp1", "wp2",
        "qc0", "qc1", "qc2", "wq0", "wq1", "wq2",
        "h2p", "hp2", "hp3", "hp4", "hp5", "hp6",
        "h2q", "hq2", "hq3", "hq4", "hq5", "hq6",
        "h2pq", "hpq2", "hpq3", "hpq4", "hpq5", "hpq6",
    ]

    def emit_setup(Ltot, used_cs):
        sl = []
        sl.append("    const Vec d2 = v_fmadd(in.pq_x, in.pq_x, v_fmadd(in.pq_y, in.pq_y, v_mul(in.pq_z, in.pq_z)));")
        sl.append(f"    Vec F[{Ltot + 1}];")
        sl.append(f"    const BoysScale<{Ltot}> scale(v_mul(v_mul(in.p, in.q), d2), v_add(in.p, in.q));")
        sl.append("    scale.eval(F);")
        sl.append("    const Vec inv_pq = scale.inv;")
        sl.append("    const Vec pref = v_mul(in.pref, scale.root);")
        sl.append(f"    for (int m = 0; m <= {Ltot}; ++m) F[m] = v_mul(pref, F[m]);")
        sl.append("    const Vec rp = v_mul(in.q, inv_pq);")
        if "rq" in used_cs or any(c.startswith("wq") for c in used_cs):
            sl.append("    const Vec rq = v_mul(in.p, inv_pq);")
        need_wp = any(f"wp{ax}" in used_cs for ax in range(3))
        if need_wp:
            sl.append("    const Vec nrp = v_neg(rp);")
        for ax, s in enumerate(("x", "y", "z")):
            if f"pa{ax}" in used_cs:
                sl.append(f"    const Vec pa{ax} = in.pa_{s};")
            if f"wp{ax}" in used_cs:
                sl.append(f"    const Vec wp{ax} = v_mul(nrp, in.pq_{s});")
            if f"qc{ax}" in used_cs:
                sl.append(f"    const Vec qc{ax} = in.qc_{s};")
            if f"wq{ax}" in used_cs:
                sl.append(f"    const Vec wq{ax} = v_mul(rq, in.pq_{s});")
        if "h2p" in used_cs or any(c.startswith("hp") and not c.startswith("hpq") for c in used_cs):
            sl.append("    const Vec h2p = in.h2p;")
            for k in range(2, 7):
                if f"hp{k}" in used_cs:
                    sl.append(f"    const Vec hp{k} = v_mul(v_set1({float(k)}), h2p);")
        if "h2q" in used_cs or any(c.startswith("hq") for c in used_cs):
            sl.append("    const Vec h2q = in.h2q;")
            for k in range(2, 7):
                if f"hq{k}" in used_cs:
                    sl.append(f"    const Vec hq{k} = v_mul(v_set1({float(k)}), h2q);")
        if "h2pq" in used_cs or any(c.startswith("hpq") for c in used_cs):
            sl.append("    const Vec h2pq = v_mul(v_set1(0.5), inv_pq);")
            for k in range(2, 7):
                if f"hpq{k}" in used_cs:
                    sl.append(f"    const Vec hpq{k} = v_mul(v_set1({float(k)}), h2pq);")
        if "rp" not in used_cs:
            sl.append("    (void)rp;")
        return sl

    for cid, cls in enumerate(CLASSES):
        sel = table[cid]
        need_q1 = (sel[0] == 'H')
        need_acc = (sel[1] == 'H')
        need_ev = (sel[2] == 'H')
        if not (need_q1 or need_acc or need_ev):
            continue

        la, lb, lc, ld = cls
        tag = tag_of(cls)
        Ltot = la + lb + lc + ld
        nodes, out_vars = build_os_vrr_dag(la, lb, lc, ld)
        ne_nf = len(out_vars)

        used_cs = set()
        for _, kind, args in nodes:
            _, cs = hgp_node_deps_and_consts(kind, args)
            used_cs.update(cs)

        if len(nodes) <= CHUNK_THRESHOLD:
            small_hgp = (len(nodes) <= 64)
            if small_hgp:
                w("template <bool Accum>")
                w(f"static inline void hgp_core_{tag}(const PrimLaneBatch& in, Vec* __restrict__ acc) {{")
            else:
                w(f"__attribute__((noinline)) static void hgp_core_{tag}(const PrimLaneBatch& in, Vec* __restrict__ acc, bool accum) {{")
            for ln in emit_setup(Ltot, used_cs):
                w(ln)
            for vname, kind, args in nodes:
                w(f"    const Vec {vname} = {hgp_format_expr(kind, args, lambda x: x)};")
            if small_hgp:
                w("    if constexpr (Accum) {")
            else:
                w("    if (accum) {")
            for i, ov in enumerate(out_vars):
                w(f"        acc[{i}] = v_add(acc[{i}], {ov});")
            w("    } else {")
            for i, ov in enumerate(out_vars):
                w(f"        acc[{i}] = {ov};")
            w("    }")
            w("}")
            w("")

            if need_acc:
                w(f"void hgp_init_{tag}(const PrimLaneBatch& in, Vec* __restrict__ acc) {{")
                w(f"    hgp_core_{tag}{'<false>(in, acc)' if small_hgp else '(in, acc, false)'};")
                w("}")
                w(f"void hgp_accum_{tag}(const PrimLaneBatch& in, Vec* __restrict__ acc) {{")
                w(f"    hgp_core_{tag}{'<true>(in, acc)' if small_hgp else '(in, acc, true)'};")
                w("}")
            if need_ev or need_q1:
                w(f"void hgp_eval_{tag}(const PrimLaneBatch& in, double* __restrict__ lane_out, int lane_stride) {{")
                w(f"    alignas(64) Vec acc[{ne_nf}];")
                w(f"    hgp_core_{tag}{'<false>(in, acc)' if small_hgp else '(in, acc, false)'};")
                w(f"    v_unpack_lanes(acc, lane_out, lane_stride, {ne_nf});")
                w("}")
            if need_q1:
                w(f"void hgp_q1_{tag}(const PrimLaneBatchQ1& in, double* __restrict__ lane_out, int lane_stride) {{")
                w(f"    hgp_eval_{tag}(in.base, lane_out, lane_stride);")
                w("}")
            w("")
        else:
            # Chunked SSA stages (> 300 nodes on 16-YMM AVX2, e.g., 3310, 3211)
            n2c = {vn: idx // CHUNK_SZ for idx, (vn, _, _) in enumerate(nodes)}
            exported = set(out_vars)
            for idx, (vn, kind, args) in enumerate(nodes):
                c_idx = idx // CHUNK_SZ
                deps, _ = hgp_node_deps_and_consts(kind, args)
                for d in deps:
                    if n2c[d] < c_idx:
                        exported.add(d)
            slots = {vn: sidx for sidx, (vn, _, _) in enumerate(n for n in nodes if n[0] in exported)}
            n_stages = (len(nodes) + CHUNK_SZ - 1) // CHUNK_SZ

            ctx_fields = [f for f in all_ctx_fields if f in used_cs]
            w(f"struct alignas(64) HgpCtx_{tag} {{")
            for cf in ctx_fields:
                w(f"    Vec {cf};")
            w(f"    Vec F[{Ltot + 1}];")
            w("};")
            for st in range(n_stages):
                chunk = nodes[st * CHUNK_SZ : (st + 1) * CHUNK_SZ]
                st_cs = set()
                need_F = False
                for _, kind, args in chunk:
                    if kind == "base":
                        need_F = True
                    _, cs = hgp_node_deps_and_consts(kind, args)
                    st_cs.update(cs)
                w(f"__attribute__((noinline)) static void hgp_stage_{tag}_{st}(const HgpCtx_{tag}& ctx, Vec* __restrict__ scratch) {{")
                for cf in ctx_fields:
                    if cf in st_cs:
                        w(f"    const Vec {cf} = ctx.{cf};")
                if need_F:
                    w("    const Vec* F = ctx.F;")
                for vn, kind, args in chunk:
                    def res(dep, cur_st=st, n2c=n2c, slots=slots):
                        return f"scratch[{slots[dep]}]" if n2c[dep] < cur_st else dep
                    w(f"    const Vec {vn} = {hgp_format_expr(kind, args, res)};")
                    if vn in slots:
                        w(f"    scratch[{slots[vn]}] = {vn};")
                w("}")

            w(f"__attribute__((noinline)) static void hgp_run_stages_{tag}(const PrimLaneBatch& in, Vec* __restrict__ scratch) {{")
            for ln in emit_setup(Ltot, used_cs):
                w(ln)
            w(f"    HgpCtx_{tag} ctx;")
            for cf in ctx_fields:
                w(f"    ctx.{cf} = {cf};")
            w(f"    for (int m = 0; m <= {Ltot}; ++m) ctx.F[m] = F[m];")
            for st in range(n_stages):
                w(f"    hgp_stage_{tag}_{st}(ctx, scratch);")
            w("}")
            if need_acc:
                w(f"void hgp_init_{tag}(const PrimLaneBatch& in, Vec* __restrict__ acc) {{")
                w(f"    alignas(64) Vec scratch[{len(slots)}];")
                w(f"    hgp_run_stages_{tag}(in, scratch);")
                for i, ov in enumerate(out_vars):
                    w(f"    acc[{i}] = scratch[{slots[ov]}];")
                w("}")
                w(f"void hgp_accum_{tag}(const PrimLaneBatch& in, Vec* __restrict__ acc) {{")
                w(f"    alignas(64) Vec scratch[{len(slots)}];")
                w(f"    hgp_run_stages_{tag}(in, scratch);")
                for i, ov in enumerate(out_vars):
                    w(f"    acc[{i}] = v_add(acc[{i}], scratch[{slots[ov]}]);")
                w("}")
            if need_ev or need_q1:
                w(f"void hgp_eval_{tag}(const PrimLaneBatch& in, double* __restrict__ lane_out, int lane_stride) {{")
                w(f"    alignas(64) Vec scratch[{len(slots)}];")
                w(f"    hgp_run_stages_{tag}(in, scratch);")
                i = 0
                if width == 8:
                    while i + 8 <= ne_nf:
                        vs = ", ".join(f"scratch[{slots[out_vars[i + u]]}]" for u in range(8))
                        w(f"    v_store_lanes_8(lane_out, lane_stride, {i}, {vs});")
                        i += 8
                while i + 4 <= ne_nf:
                    vs = ", ".join(f"scratch[{slots[out_vars[i + u]]}]" for u in range(4))
                    w(f"    v_store_lanes_4(lane_out, lane_stride, {i}, {vs});")
                    i += 4
                if i < ne_nf:
                    w(f"    alignas(64) double tmp[{width}];")
                    for j in range(i, ne_nf):
                        w(f"    v_storeu(tmp, scratch[{slots[out_vars[j]]}]);")
                        w(f"    for (int l = 0; l < {width}; ++l) lane_out[l * lane_stride + {j}] = tmp[l];")
                w("}")
            if need_q1:
                w(f"void hgp_q1_{tag}(const PrimLaneBatchQ1& in, double* __restrict__ lane_out, int lane_stride) {{")
                w(f"    hgp_eval_{tag}(in.base, lane_out, lane_stride);")
                w("}")
            w("")

    w(f"}} // namespace {ns}")
    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")


# ==============================================================================
# 5. Constant-Offset CSR YZ_row & Fused 1D-HRR Rys Generator
# ==============================================================================
def gen_rys_tus(out_path_0, out_path_1, width):
    ns = "jk_avx2" if width == 4 else "jk_avx512"
    table = TABLE_AVX2 if width == 4 else TABLE_AVX512
    reg_blk = 4 if width == 4 else 8

    def emit_file(out_path, cid_range, emit_table=False):
        lines = []
        w = lines.append
        w(f"// Auto-generated by gen_kernels.py — CSR YZ_row & fused 1D-HRR constant-offset Rys ({ns}, W={width})")
        w(f"#define JK_SIMD_WIDTH {width}")
        w('#include "../special_simd.h"')
        w('#include "../kernels_isa.h"')
        w("")
        w(f"namespace {ns} {{")
        w("")

        if emit_table:
            for cid, cls in enumerate(CLASSES):
                tag = tag_of(cls)
                sel = table[cid]
                if sel[0] == 'H':
                    w(f"void hgp_q1_{tag}(const PrimLaneBatchQ1&, double*, int);")
                elif cid not in cid_range:
                    w(f"void rys_q1_{tag}(const PrimLaneBatchQ1&, double*, int);")
                if sel[1] == 'H':
                    w(f"void hgp_init_{tag}(const PrimLaneBatch&, Vec*);")
                    w(f"void hgp_accum_{tag}(const PrimLaneBatch&, Vec*);")
                elif cid not in cid_range:
                    w(f"void rys_init_{tag}(const PrimLaneBatch&, Vec*);")
                    w(f"void rys_accum_{tag}(const PrimLaneBatch&, Vec*);")
                if sel[2] == 'H':
                    w(f"void hgp_eval_{tag}(const PrimLaneBatch&, double*, int);")
                elif cid not in cid_range:
                    w(f"void rys_eval_{tag}(const PrimLaneBatch&, double*, int);")
            w("")

        # Unrolled 1D VRR into G_out[e][r][f] (for rys_accum / rys_eval)
        w("template <int LAB, int LCD, int NR, int FSTRIDE>")
        w("static inline void rys_vrr_1d_store(int r, Vec w0, Vec c0, Vec cp, Vec b10, Vec b01, Vec b00, Vec G_out[LAB + 1][NR][FSTRIDE]) {")
        w("    Vec g_prev[LAB + 1], g_cur[LAB + 1], g_next[LAB + 1];")
        w("    g_prev[0] = w0;")
        w("    G_out[0][r][0] = w0;")
        w("    if constexpr (LAB >= 1) {")
        w("        g_prev[1] = v_mul(c0, w0);")
        w("        G_out[1][r][0] = g_prev[1];")
        w("        Vec eb10 = b10;")
        w("        #pragma GCC unroll 8")
        w("        for (int e = 1; e < LAB; ++e) {")
        w("            g_prev[e + 1] = v_fmadd(c0, g_prev[e], v_mul(eb10, g_prev[e - 1]));")
        w("            G_out[e + 1][r][0] = g_prev[e + 1];")
        w("            if (e + 1 < LAB) eb10 = v_add(eb10, b10);")
        w("        }")
        w("    }")
        w("    if constexpr (LCD >= 1) {")
        w("        Vec eb00[LAB + 1];")
        w("        if constexpr (LAB >= 1) {")
        w("            eb00[1] = b00;")
        w("            #pragma GCC unroll 8")
        w("            for (int e = 2; e <= LAB; ++e) eb00[e] = v_add(eb00[e - 1], b00);")
        w("        }")
        w("        g_cur[0] = v_mul(cp, g_prev[0]);")
        w("        G_out[0][r][1] = g_cur[0];")
        w("        #pragma GCC unroll 8")
        w("        for (int e = 1; e <= LAB; ++e) {")
        w("            g_cur[e] = v_fmadd(cp, g_prev[e], v_mul(eb00[e], g_prev[e - 1]));")
        w("            G_out[e][r][1] = g_cur[e];")
        w("        }")
        w("        Vec fb01 = b01;")
        w("        #pragma GCC unroll 8")
        w("        for (int f = 1; f < LCD; ++f) {")
        w("            g_next[0] = v_fmadd(cp, g_cur[0], v_mul(fb01, g_prev[0]));")
        w("            G_out[0][r][f + 1] = g_next[0];")
        w("            #pragma GCC unroll 8")
        w("            for (int e = 1; e <= LAB; ++e) {")
        w("                g_next[e] = v_fmadd(cp, g_cur[e], v_fmadd(fb01, g_prev[e], v_mul(eb00[e], g_cur[e - 1])));")
        w("                G_out[e][r][f + 1] = g_next[e];")
        w("            }")
        w("            #pragma GCC unroll 8")
        w("            for (int e = 0; e <= LAB; ++e) {")
        w("                g_prev[e] = g_cur[e];")
        w("                g_cur[e] = g_next[e];")
        w("            }")
        w("            if (f + 1 < LCD) fb01 = v_add(fb01, b01);")
        w("        }")
        w("    }")
        w("}")
        w("")

        # Unrolled fused 1D VRR + 1D Bra/Ket HRR into I_out[a][b][r][c*(LD+1)+d] (for rys_q1)
        w("template <int LA, int LB, int LC, int LD, int NR, int KSTRIDE>")
        w("static inline void rys_vrr_hrr_1d_axis(int r, Vec w0, Vec c0, Vec cp, Vec b10, Vec b01, Vec b00, Vec ab, Vec cd, Vec I_out[LA + 1][LB + 1][NR][KSTRIDE]) {")
        w("    constexpr int LAB = LA + LB, LCD = LC + LD;")
        w("    Vec E[LAB + 1][LCD + 1];")
        w("    E[0][0] = w0;")
        w("    if constexpr (LAB >= 1) {")
        w("        E[1][0] = v_mul(c0, w0);")
        w("        Vec eb10 = b10;")
        w("        #pragma GCC unroll 8")
        w("        for (int e = 1; e < LAB; ++e) {")
        w("            E[e + 1][0] = v_fmadd(c0, E[e][0], v_mul(eb10, E[e - 1][0]));")
        w("            if (e + 1 < LAB) eb10 = v_add(eb10, b10);")
        w("        }")
        w("    }")
        w("    if constexpr (LCD >= 1) {")
        w("        Vec eb00[LAB + 1];")
        w("        if constexpr (LAB >= 1) {")
        w("            eb00[1] = b00;")
        w("            #pragma GCC unroll 8")
        w("            for (int e = 2; e <= LAB; ++e) eb00[e] = v_add(eb00[e - 1], b00);")
        w("        }")
        w("        E[0][1] = v_mul(cp, w0);")
        w("        #pragma GCC unroll 8")
        w("        for (int e = 1; e <= LAB; ++e) {")
        w("            E[e][1] = v_fmadd(cp, E[e][0], v_mul(eb00[e], E[e - 1][0]));")
        w("        }")
        w("        Vec fb01 = b01;")
        w("        #pragma GCC unroll 8")
        w("        for (int f = 1; f < LCD; ++f) {")
        w("            E[0][f + 1] = v_fmadd(cp, E[0][f], v_mul(fb01, E[0][f - 1]));")
        w("            #pragma GCC unroll 8")
        w("            for (int e = 1; e <= LAB; ++e) {")
        w("                E[e][f + 1] = v_fmadd(cp, E[e][f], v_fmadd(fb01, E[e][f - 1], v_mul(eb00[e], E[e - 1][f])));")
        w("            }")
        w("            if (f + 1 < LCD) fb01 = v_add(fb01, b01);")
        w("        }")
        w("    }")
        w("    Vec H[LAB + 1][LB + 1][LCD + 1];")
        w("    #pragma GCC unroll 8")
        w("    for (int e = 0; e <= LAB; ++e)")
        w("        #pragma GCC unroll 8")
        w("        for (int f = 0; f <= LCD; ++f)")
        w("            H[e][0][f] = E[e][f];")
        w("    if constexpr (LB >= 1) {")
        w("        #pragma GCC unroll 4")
        w("        for (int b = 0; b < LB; ++b)")
        w("            #pragma GCC unroll 8")
        w("            for (int a = 0; a <= LAB - (b + 1); ++a)")
        w("                #pragma GCC unroll 8")
        w("                for (int f = 0; f <= LCD; ++f)")
        w("                    H[a][b + 1][f] = v_fmadd(ab, H[a][b][f], H[a + 1][b][f]);")
        w("    }")
        w("    #pragma GCC unroll 4")
        w("    for (int a = 0; a <= LA; ++a) {")
        w("        #pragma GCC unroll 4")
        w("        for (int b = 0; b <= LB; ++b) {")
        w("            if constexpr (LD == 0) {")
        w("                #pragma GCC unroll 4")
        w("                for (int c = 0; c <= LC; ++c) I_out[a][b][r][c] = H[a][b][c];")
        w("            } else {")
        w("                Vec T[LCD + 1][LD + 1];")
        w("                #pragma GCC unroll 8")
        w("                for (int f = 0; f <= LCD; ++f) T[f][0] = H[a][b][f];")
        w("                #pragma GCC unroll 4")
        w("                for (int d = 0; d < LD; ++d)")
        w("                    #pragma GCC unroll 8")
        w("                    for (int c = 0; c <= LCD - (d + 1); ++c)")
        w("                        T[c][d + 1] = v_fmadd(cd, T[c][d], T[c + 1][d]);")
        w("                #pragma GCC unroll 4")
        w("                for (int c = 0; c <= LC; ++c)")
        w("                    #pragma GCC unroll 4")
        w("                    for (int d = 0; d <= LD; ++d)")
        w("                        I_out[a][b][r][c * (LD + 1) + d] = T[c][d];")
        w("            }")
        w("        }")
        w("    }")
        w("}")
        w("")

        for cid in cid_range:
            cls = CLASSES[cid]
            la, lb, lc, ld = cls
            tag = tag_of(cls)
            sel = table[cid]
            need_q1 = (sel[0] == 'R')
            need_acc = (sel[1] == 'R')
            need_ev = (sel[2] == 'R')
            if not (need_q1 or need_acc or need_ev):
                continue

            LAB = la + lb
            LCD = lc + ld
            Nr = (LAB + LCD) // 2 + 1
            e_cs = e_list(la, lb)
            f_cs = e_list(lc, ld)
            ne, nf = len(e_cs), len(f_cs)
            ne_nf = ne * nf

            # --- 1. rys_init_<tag>, rys_accum_<tag> & rys_eval_<tag> with L1d YZ_row = Gy*Gz CSR factoring ---
            if need_acc or need_ev:
                small_rys_tpl = (ne_nf <= 36)
                if small_rys_tpl:
                    w("template <bool Accum>")
                    w(f"static inline void rys_core_{tag}(const PrimLaneBatch& in, Vec* __restrict__ acc) {{")
                else:
                    w(f"__attribute__((noinline)) static void rys_core_{tag}(const PrimLaneBatch& in, Vec* __restrict__ acc, bool accum) {{")
                w("    const Vec root = v_rsqrt(v_add(in.p, in.q));")
                w("    const Vec inv_pq = v_mul(root, root);")
                w("    const Vec rp = v_mul(in.q, inv_pq);")
                w("    const Vec rho = v_mul(in.p, rp);")
                w("    const Vec x = v_mul(rho, v_fmadd(in.pq_x, in.pq_x, v_fmadd(in.pq_y, in.pq_y, v_mul(in.pq_z, in.pq_z))));")
                w(f"    Vec R[{Nr}], W[{Nr}];")
                w(f"    eval_rys<{Nr}>(x, v_mul(in.pref, root), R, W);")
                if LAB == 0 and LCD == 0:
                    w("    if constexpr (Accum) acc[0] = v_add(acc[0], W[0]);")
                    w("    else acc[0] = W[0];")
                else:
                    fstride_x = (LCD + 1) | 1
                    yz_e_list = []
                    yz_e_map = {}
                    yz_e_members = []
                    for e_idx, (ex, ey, ez) in enumerate(e_cs):
                        if (ey, ez) not in yz_e_map:
                            yz_e_map[(ey, ez)] = len(yz_e_list)
                            yz_e_list.append((ey, ez))
                            yz_e_members.append([])
                        yz_e_members[yz_e_map[(ey, ez)]].append((e_idx, ex))
                    yz_f_list = []
                    yz_f_map = {}
                    for _, fy, fz in f_cs:
                        if (fy, fz) not in yz_f_map:
                            yz_f_map[(fy, fz)] = len(yz_f_list)
                            yz_f_list.append((fy, fz))
                    nyz_e, nyz_f = len(yz_e_list), len(yz_f_list)
                    fstride_yz = nyz_f | 1
                    f_fx = [c[0] for c in f_cs]
                    f_yz = [yz_f_map[(c[1], c[2])] for c in f_cs]
                    f_fy = [y for y, _ in yz_f_list]
                    f_fz = [z for _, z in yz_f_list]

                    eyz_ey = [y for y, _ in yz_e_list]
                    eyz_ez = [z for _, z in yz_e_list]
                    csr_offsets = [0]
                    csr_e_idx = []
                    csr_ex = []
                    for grp in yz_e_members:
                        for e_idx, ex in grp:
                            csr_e_idx.append(e_idx)
                            csr_ex.append(ex)
                        csr_offsets.append(len(csr_e_idx))

                    w("    const Vec rq = v_mul(in.p, inv_pq);")
                    w("    const Vec one = v_set1(1.0);")
                    w(f"    const Vec h2p = {'in.h2p' if LAB >= 2 else 'v_zero()'};")
                    w(f"    const Vec h2q = {'in.h2q' if LCD >= 2 else 'v_zero()'};")
                    w("    const Vec h2pq = v_mul(v_set1(0.5), inv_pq);")
                    w(f"    alignas(64) Vec Gx_all[{LAB+1}][{Nr}][{fstride_x}];")
                    w(f"    alignas(64) Vec Gy_all[{LAB+1}][{Nr}][{fstride_x}];")
                    w(f"    alignas(64) Vec Gz_all[{LAB+1}][{Nr}][{fstride_x}];")
                    if Nr <= 3:
                        w("    #pragma GCC unroll 8")
                    w(f"    for (int r = 0; r < {Nr}; ++r) {{")
                    w("        const Vec u = R[r];")
                    w("        const Vec rpu = v_mul(rp, u);")
                    w("        const Vec rqu = v_mul(rq, u);")
                    w("        const Vec b00 = v_mul(h2pq, u);")
                    w("        const Vec b10 = v_mul(h2p, v_sub(one, rpu));")
                    w("        const Vec b01 = v_mul(h2q, v_sub(one, rqu));")
                    w(f"        rys_vrr_1d_store<{LAB},{LCD},{Nr},{fstride_x}>(r, one, v_fnmadd(rpu, in.pq_x, in.pa_x), v_fmadd(rqu, in.pq_x, in.qc_x), b10, b01, b00, Gx_all);")
                    w(f"        rys_vrr_1d_store<{LAB},{LCD},{Nr},{fstride_x}>(r, one, v_fnmadd(rpu, in.pq_y, in.pa_y), v_fmadd(rqu, in.pq_y, in.qc_y), b10, b01, b00, Gy_all);")
                    w(f"        rys_vrr_1d_store<{LAB},{LCD},{Nr},{fstride_x}>(r, W[r], v_fnmadd(rpu, in.pq_z, in.pa_z), v_fmadd(rqu, in.pq_z, in.qc_z), b10, b01, b00, Gz_all);")
                    w("    }")
                    w(f"    static constexpr uint8_t kEy[{nyz_e}] = {{{','.join(map(str, eyz_ey))}}};")
                    w(f"    static constexpr uint8_t kEz[{nyz_e}] = {{{','.join(map(str, eyz_ez))}}};")
                    w(f"    static constexpr uint8_t kOff[{nyz_e + 1}] = {{{','.join(map(str, csr_offsets))}}};")
                    w(f"    static constexpr uint8_t kEIdx[{ne}] = {{{','.join(map(str, csr_e_idx))}}};")
                    w(f"    static constexpr uint8_t kEx[{ne}] = {{{','.join(map(str, csr_ex))}}};")
                    if nf > 16:
                        w(f"    static constexpr uint8_t kFx[{nf}] = {{{','.join(map(str, f_fx))}}};")
                        w(f"    static constexpr uint8_t kFyz[{nf}] = {{{','.join(map(str, f_yz))}}};")
                    w(f"    alignas(64) Vec YZ_row[{Nr}][{fstride_yz}];")
                    w(f"    for (int g = 0; g < {nyz_e}; ++g) {{")
                    w("        const Vec* __restrict__ gy = &Gy_all[kEy[g]][0][0];")
                    w("        const Vec* __restrict__ gz = &Gz_all[kEz[g]][0][0];")
                    for r in range(Nr):
                        rg = r * fstride_x
                        for jf in range(nyz_f):
                            w(f"        YZ_row[{r}][{jf}] = v_mul(gy[{rg + f_fy[jf]}], gz[{rg + f_fz[jf]}]);")
                    w("        const Vec* __restrict__ yz = &YZ_row[0][0];")
                    w("        for (int m = kOff[g]; m < kOff[g + 1]; ++m) {")
                    w("            const Vec* __restrict__ gx = &Gx_all[kEx[m]][0][0];")
                    w(f"            Vec* __restrict__ dst = acc + int(kEIdx[m]) * {nf};")
                    cond_acc = "if constexpr (Accum)" if small_rys_tpl else "if (accum)"
                    f_idx = 0
                    if nf > 16:
                        n_blk = (nf // reg_blk) * reg_blk
                        w(f"            for (int f = 0; f < {n_blk}; f += {reg_blk}) {{")
                        for u in range(reg_blk):
                            w(f"                const int fx{u} = kFx[f + {u}], fyz{u} = kFyz[f + {u}];")
                        for u in range(reg_blk):
                            w(f"                Vec a{u} = v_mul(gx[fx{u}], yz[fyz{u}]);")
                        for r in range(1, Nr):
                            rx, ryz = r * fstride_x, r * fstride_yz
                            for u in range(reg_blk):
                                w(f"                a{u} = v_fmadd(gx[{rx} + fx{u}], yz[{ryz} + fyz{u}], a{u});")
                        w(f"                {cond_acc} {{")
                        for u in range(reg_blk):
                            w(f"                    dst[f + {u}] = v_add(dst[f + {u}], a{u});")
                        w("                } else {")
                        for u in range(reg_blk):
                            w(f"                    dst[f + {u}] = a{u};")
                        w("                }")
                        w("            }")
                        f_idx = n_blk
                    else:
                        while f_idx + reg_blk <= nf:
                            w("            {")
                            for u in range(reg_blk):
                                ox, oyz = f_fx[f_idx + u], f_yz[f_idx + u]
                                w(f"                Vec a{u} = v_mul(gx[{ox}], yz[{oyz}]);")
                            for r in range(1, Nr):
                                rx, ryz = r * fstride_x, r * fstride_yz
                                for u in range(reg_blk):
                                    ox, oyz = rx + f_fx[f_idx + u], ryz + f_yz[f_idx + u]
                                    w(f"                a{u} = v_fmadd(gx[{ox}], yz[{oyz}], a{u});")
                            w(f"                {cond_acc} {{")
                            for u in range(reg_blk):
                                w(f"                    dst[{f_idx + u}] = v_add(dst[{f_idx + u}], a{u});")
                            w("                } else {")
                            for u in range(reg_blk):
                                w(f"                    dst[{f_idx + u}] = a{u};")
                            w("                }")
                            w("            }")
                            f_idx += reg_blk
                    if width == 8 and f_idx + 4 <= nf:
                        w("            {")
                        for u in range(4):
                            ox, oyz = f_fx[f_idx + u], f_yz[f_idx + u]
                            w(f"                Vec a{u} = v_mul(gx[{ox}], yz[{oyz}]);")
                        for r in range(1, Nr):
                            rx, ryz = r * fstride_x, r * fstride_yz
                            for u in range(4):
                                ox, oyz = rx + f_fx[f_idx + u], ryz + f_yz[f_idx + u]
                                w(f"                a{u} = v_fmadd(gx[{ox}], yz[{oyz}], a{u});")
                        w(f"                {cond_acc} {{")
                        for u in range(4):
                            w(f"                    dst[{f_idx + u}] = v_add(dst[{f_idx + u}], a{u});")
                        w("                } else {")
                        for u in range(4):
                            w(f"                    dst[{f_idx + u}] = a{u};")
                        w("                }")
                        w("            }")
                        f_idx += 4
                    while f_idx < nf:
                        w("            {")
                        ox, oyz = f_fx[f_idx], f_yz[f_idx]
                        w(f"                Vec a0 = v_mul(gx[{ox}], yz[{oyz}]);")
                        for r in range(1, Nr):
                            rx, ryz = r * fstride_x, r * fstride_yz
                            w(f"                a0 = v_fmadd(gx[{rx + ox}], yz[{ryz + oyz}], a0);")
                        w(f"                {cond_acc} dst[{f_idx}] = v_add(dst[{f_idx}], a0);")
                        w(f"                else dst[{f_idx}] = a0;")
                        w("            }")
                        f_idx += 1
                    w("        }")
                    w("    }")
                w("}")
                w("")

                if need_acc:
                    w(f"void rys_init_{tag}(const PrimLaneBatch& in, Vec* __restrict__ acc) {{")
                    w(f"    rys_core_{tag}{'<false>(in, acc)' if small_rys_tpl else '(in, acc, false)'};")
                    w("}")
                    w(f"void rys_accum_{tag}(const PrimLaneBatch& in, Vec* __restrict__ acc) {{")
                    w(f"    rys_core_{tag}{'<true>(in, acc)' if small_rys_tpl else '(in, acc, true)'};")
                    w("}")
                    w("")

                if need_ev:
                    w(f"void rys_eval_{tag}(const PrimLaneBatch& in, double* __restrict__ lane_out, int lane_stride) {{")
                    w(f"    alignas(64) Vec acc[{ne_nf}];")
                    w(f"    rys_core_{tag}{'<false>(in, acc)' if small_rys_tpl else '(in, acc, false)'};")
                    w(f"    v_unpack_lanes(acc, lane_out, lane_stride, {ne_nf});")
                    w("}")
                    w("")

            # --- 2. rys_q1_<tag>: route large nab*ncd >= 900 classes through [e,0|f,0] rys_eval ---
            if need_q1:
                ca = cart_comps(la)
                cb = cart_comps(lb)
                cc = cart_comps(lc)
                cd_l = cart_comps(ld)
                bra_pairs = [(a, b) for a in ca for b in cb]
                ket_pairs = [(c, d) for c in cc for d in cd_l]
                nab, ncd = len(bra_pairs), len(ket_pairs)
                if nab * ncd >= 900 and need_ev:
                    w(f"void rys_q1_{tag}(const PrimLaneBatchQ1& inq, double* __restrict__ lane_out, int lane_stride) {{")
                    w(f"    rys_eval_{tag}(inq.base, lane_out, lane_stride);")
                    w("}")
                    w("")
                    continue
                kstride = ((lc + 1) * (ld + 1)) | 1
                ket_kx = [c[0] * (ld + 1) + d[0] for c, d in ket_pairs]
                ket_ky = [c[1] * (ld + 1) + d[1] for c, d in ket_pairs]
                ket_kz = [c[2] * (ld + 1) + d[2] for c, d in ket_pairs]

                w(f"void rys_q1_{tag}(const PrimLaneBatchQ1& inq, double* __restrict__ lane_out, int lane_stride) {{")
                w("    const PrimLaneBatch& in = inq.base;")
                w("    const Vec root = v_rsqrt(v_add(in.p, in.q));")
                w("    const Vec inv_pq = v_mul(root, root);")
                w("    const Vec rp = v_mul(in.q, inv_pq);")
                w("    const Vec rho = v_mul(in.p, rp);")
                w("    const Vec x = v_mul(rho, v_fmadd(in.pq_x, in.pq_x, v_fmadd(in.pq_y, in.pq_y, v_mul(in.pq_z, in.pq_z))));")
                w(f"    Vec R[{Nr}], W[{Nr}];")
                w(f"    eval_rys<{Nr}>(x, v_mul(in.pref, root), R, W);")
                if LAB == 0 and LCD == 0:
                    w(f"    alignas(64) double tmp[{width}];")
                    w("    v_storeu(tmp, W[0]);")
                    w(f"    for (int l = 0; l < {width}; ++l) lane_out[l * lane_stride] = tmp[l];")
                elif la == 1 and lb == 0 and lc == 0 and ld == 0:
                    w("    const Vec rpu = v_mul(rp, R[0]);")
                    w("    const Vec v0 = v_mul(v_fnmadd(rpu, in.pq_x, in.pa_x), W[0]);")
                    w("    const Vec v1 = v_mul(v_fnmadd(rpu, in.pq_y, in.pa_y), W[0]);")
                    w("    const Vec v2 = v_mul(v_fnmadd(rpu, in.pq_z, in.pa_z), W[0]);")
                    w("    v_store_lanes_4(lane_out, lane_stride, 0, v0, v1, v2, v_zero());")
                else:
                    w("    const Vec rq = v_mul(in.p, inv_pq);")
                    w("    const Vec one = v_set1(1.0);")
                    w(f"    const Vec h2p = {'in.h2p' if LAB >= 2 else 'v_zero()'};")
                    w(f"    const Vec h2q = {'in.h2q' if LCD >= 2 else 'v_zero()'};")
                    w("    const Vec h2pq = v_mul(v_set1(0.5), inv_pq);")
                    w(f"    alignas(64) Vec Ix[{la+1}][{lb+1}][{Nr}][{kstride}];")
                    w(f"    alignas(64) Vec Iy[{la+1}][{lb+1}][{Nr}][{kstride}];")
                    w(f"    alignas(64) Vec Iz[{la+1}][{lb+1}][{Nr}][{kstride}];")
                    if Nr <= 3:
                        w("    #pragma GCC unroll 8")
                    w(f"    for (int r = 0; r < {Nr}; ++r) {{")
                    w("        const Vec u = R[r];")
                    w("        const Vec rpu = v_mul(rp, u);")
                    w("        const Vec rqu = v_mul(rq, u);")
                    w("        const Vec b00 = v_mul(h2pq, u);")
                    w("        const Vec b10 = v_mul(h2p, v_sub(one, rpu));")
                    w("        const Vec b01 = v_mul(h2q, v_sub(one, rqu));")
                    w(f"        rys_vrr_hrr_1d_axis<{la},{lb},{lc},{ld},{Nr},{kstride}>(r, one, v_fnmadd(rpu, in.pq_x, in.pa_x), v_fmadd(rqu, in.pq_x, in.qc_x), b10, b01, b00, inq.ab_x, inq.cd_x, Ix);")
                    w(f"        rys_vrr_hrr_1d_axis<{la},{lb},{lc},{ld},{Nr},{kstride}>(r, one, v_fnmadd(rpu, in.pq_y, in.pa_y), v_fmadd(rqu, in.pq_y, in.qc_y), b10, b01, b00, inq.ab_y, inq.cd_y, Iy);")
                    w(f"        rys_vrr_hrr_1d_axis<{la},{lb},{lc},{ld},{Nr},{kstride}>(r, W[r], v_fnmadd(rpu, in.pq_z, in.pa_z), v_fmadd(rqu, in.pq_z, in.qc_z), b10, b01, b00, inq.ab_z, inq.cd_z, Iz);")
                    w("    }")
                    if ncd > 16:
                        w(f"    static constexpr uint8_t kKx[{ncd}] = {{{','.join(map(str, ket_kx))}}};")
                        w(f"    static constexpr uint8_t kKy[{ncd}] = {{{','.join(map(str, ket_ky))}}};")
                        w(f"    static constexpr uint8_t kKz[{ncd}] = {{{','.join(map(str, ket_kz))}}};")
                    if nab > 1:
                        w(f"    static constexpr uint8_t kAx[{nab}] = {{{','.join(str(a[0]) for a,_ in bra_pairs)}}};")
                        w(f"    static constexpr uint8_t kAy[{nab}] = {{{','.join(str(a[1]) for a,_ in bra_pairs)}}};")
                        w(f"    static constexpr uint8_t kAz[{nab}] = {{{','.join(str(a[2]) for a,_ in bra_pairs)}}};")
                        w(f"    static constexpr uint8_t kBx[{nab}] = {{{','.join(str(b[0]) for _,b in bra_pairs)}}};")
                        w(f"    static constexpr uint8_t kBy[{nab}] = {{{','.join(str(b[1]) for _,b in bra_pairs)}}};")
                        w(f"    static constexpr uint8_t kBz[{nab}] = {{{','.join(str(b[2]) for _,b in bra_pairs)}}};")
                        w(f"    for (int ab = 0; ab < {nab}; ++ab) {{")
                        w("        const Vec* __restrict__ ix = &Ix[kAx[ab]][kBx[ab]][0][0];")
                        w("        const Vec* __restrict__ iy = &Iy[kAy[ab]][kBy[ab]][0][0];")
                        w("        const Vec* __restrict__ iz = &Iz[kAz[ab]][kBz[ab]][0][0];")
                        w(f"        const int base = ab * {ncd};")
                    else:
                        w("    {")
                        w("        const Vec* __restrict__ ix = &Ix[0][0][0][0];")
                        w("        const Vec* __restrict__ iy = &Iy[0][0][0][0];")
                        w("        const Vec* __restrict__ iz = &Iz[0][0][0][0];")
                        w("        constexpr int base = 0;")

                    cd = 0
                    if ncd > 16:
                        q_blk = 8 if width == 8 else 4
                        n_qblk = (ncd // q_blk) * q_blk
                        w(f"        for (int cd_i = 0; cd_i < {n_qblk}; cd_i += {q_blk}) {{")
                        for u in range(q_blk):
                            w(f"            const int kx{u} = kKx[cd_i + {u}], ky{u} = kKy[cd_i + {u}], kz{u} = kKz[cd_i + {u}];")
                        for u in range(q_blk):
                            w(f"            Vec a{u} = v_mul(ix[kx{u}], v_mul(iy[ky{u}], iz[kz{u}]));")
                        for r in range(1, Nr):
                            roff = r * kstride
                            for u in range(q_blk):
                                w(f"            a{u} = v_fmadd(ix[{roff} + kx{u}], v_mul(iy[{roff} + ky{u}], iz[{roff} + kz{u}]), a{u});")
                        if q_blk == 8:
                            w("            v_store_lanes_8(lane_out, lane_stride, base + cd_i, a0, a1, a2, a3, a4, a5, a6, a7);")
                        else:
                            w("            v_store_lanes_4(lane_out, lane_stride, base + cd_i, a0, a1, a2, a3);")
                        w("        }")
                        cd = n_qblk
                    else:
                        if width == 8:
                            while cd + 8 <= ncd:
                                w("        {")
                                for u in range(8):
                                    ox, oy, oz = ket_kx[cd + u], ket_ky[cd + u], ket_kz[cd + u]
                                    w(f"            Vec a{u} = v_mul(ix[{ox}], v_mul(iy[{oy}], iz[{oz}]));")
                                for r in range(1, Nr):
                                    roff = r * kstride
                                    for u in range(8):
                                        ox, oy, oz = roff + ket_kx[cd + u], roff + ket_ky[cd + u], roff + ket_kz[cd + u]
                                        w(f"            a{u} = v_fmadd(ix[{ox}], v_mul(iy[{oy}], iz[{oz}]), a{u});")
                                w(f"            v_store_lanes_8(lane_out, lane_stride, base + {cd}, a0, a1, a2, a3, a4, a5, a6, a7);")
                                w("        }")
                                cd += 8
                    while cd + 4 <= ncd:
                        w("        {")
                        for u in range(4):
                            ox, oy, oz = ket_kx[cd + u], ket_ky[cd + u], ket_kz[cd + u]
                            w(f"            Vec a{u} = v_mul(ix[{ox}], v_mul(iy[{oy}], iz[{oz}]));")
                        for r in range(1, Nr):
                            roff = r * kstride
                            for u in range(4):
                                ox, oy, oz = roff + ket_kx[cd + u], roff + ket_ky[cd + u], roff + ket_kz[cd + u]
                                w(f"            a{u} = v_fmadd(ix[{ox}], v_mul(iy[{oy}], iz[{oz}]), a{u});")
                        w(f"            v_store_lanes_4(lane_out, lane_stride, base + {cd}, a0, a1, a2, a3);")
                        w("        }")
                        cd += 4
                    while cd < ncd:
                        w("        {")
                        ox, oy, oz = ket_kx[cd], ket_ky[cd], ket_kz[cd]
                        w(f"            Vec a0 = v_mul(ix[{ox}], v_mul(iy[{oy}], iz[{oz}]));")
                        for r in range(1, Nr):
                            roff = r * kstride
                            w(f"            a0 = v_fmadd(ix[{roff + ox}], v_mul(iy[{roff + oy}], iz[{roff + oz}]), a0);")
                        w(f"            alignas(64) double tmp[{width}]; v_storeu(tmp, a0);")
                        w(f"            for (int l = 0; l < {width}; ++l) lane_out[l * std::ptrdiff_t(lane_stride) + base + {cd}] = tmp[l];")
                        w("        }")
                        cd += 1
                    w("    }")
                w("}")
                w("")

        if emit_table:
            w("const ClassKernels kKernels[55] = {")
            for cid, cls in enumerate(CLASSES):
                tag = tag_of(cls)
                sel = table[cid]
                nab_ncd = ncart(cls[0]) * ncart(cls[1]) * ncart(cls[2]) * ncart(cls[3])
                q1_e0f0 = (sel[0] == 'H') or (nab_ncd >= 900 and sel[2] == 'R')
                q1_f = f"hgp_q1_{tag}" if sel[0] == 'H' else f"rys_q1_{tag}"
                init_f = f"hgp_init_{tag}" if sel[1] == 'H' else f"rys_init_{tag}"
                acc_f = f"hgp_accum_{tag}" if sel[1] == 'H' else f"rys_accum_{tag}"
                ev_f = f"hgp_eval_{tag}" if sel[2] == 'H' else f"rys_eval_{tag}"
                q1_out_abcd = "false" if q1_e0f0 else "true"
                w(f"    {{{q1_f}, {init_f}, {acc_f}, {ev_f}, {q1_out_abcd}}},")
            w("};")
            w("")

        w(f"}} // namespace {ns}")
        with open(out_path, "w") as f:
            f.write("\n".join(lines) + "\n")

    emit_file(out_path_0, range(0, 36), emit_table=False)
    emit_file(out_path_1, range(36, 55), emit_table=True)


# ==============================================================================
# 6. Register-Resident Boys + OS VRR sp Fused Kernels (sp_avx2.cpp / sp_avx512.cpp)
# ==============================================================================
def gen_sp_tu(out_path, width):
    ns = "jk_avx2" if width == 4 else "jk_avx512"
    content = f"""// Auto-generated by gen_kernels.py — Register-resident Boys + OS VRR 6 sp fused kernels ({ns})
#define JK_SIMD_WIDTH {width}
#include "../special_simd.h"
#include "../kernels_isa.h"

namespace {ns} {{

// Case 0: E_MAX=1 (X=s), KET=0 (ss) -> acc_s[1] (s|s), acc_p[3] (p|s)
static void sp_vrr_e1_ss_accum(const PrimLaneBatch& p, Vec pref_p,
                               Vec* __restrict__ acc_s, Vec* __restrict__ acc_p) {{
    const Vec d2 = v_fmadd(p.pq_x, p.pq_x, v_fmadd(p.pq_y, p.pq_y, v_mul(p.pq_z, p.pq_z)));
    const BoysScale<1> scale(v_mul(v_mul(p.p, p.q), d2), v_add(p.p, p.q));
    Vec F[2];
    scale.eval(F);
    const Vec inv_sqrt = scale.root, inv_sum = scale.inv;
    const Vec rpa = v_mul(p.q, inv_sum);
    const Vec f0 = v_mul(F[0], inv_sqrt);
    const Vec f1 = v_mul(F[1], inv_sqrt);
    const Vec nrpa = v_neg(rpa);
    const Vec wpx = v_mul(nrpa, p.pq_x);
    const Vec wpy = v_mul(nrpa, p.pq_y);
    const Vec wpz = v_mul(nrpa, p.pq_z);

    acc_s[0] = v_fmadd(p.pref, f0, acc_s[0]);
    acc_p[0] = v_fmadd(pref_p, v_fmadd(p.pa_x, f0, v_mul(wpx, f1)), acc_p[0]);
    acc_p[1] = v_fmadd(pref_p, v_fmadd(p.pa_y, f0, v_mul(wpy, f1)), acc_p[1]);
    acc_p[2] = v_fmadd(pref_p, v_fmadd(p.pa_z, f0, v_mul(wpz, f1)), acc_p[2]);
}}

// Case 1: E_MAX=1 (X=s), KET=1 (ps) -> acc_s[3] (0|p), acc_p[9] (p|p)
static void sp_vrr_e1_ps_accum(const PrimLaneBatch& p, Vec pref_p,
                               Vec* __restrict__ acc_s, Vec* __restrict__ acc_p) {{
    const Vec d2 = v_fmadd(p.pq_x, p.pq_x, v_fmadd(p.pq_y, p.pq_y, v_mul(p.pq_z, p.pq_z)));
    const BoysScale<2> scale(v_mul(v_mul(p.p, p.q), d2), v_add(p.p, p.q));
    Vec F[3];
    scale.eval(F);
    const Vec inv_sqrt = scale.root, inv_sum = scale.inv;
    const Vec rpa = v_mul(p.q, inv_sum);
    const Vec rqa = v_mul(p.p, inv_sum);
    const Vec haa = v_mul(v_set1(0.5), inv_sum);
    const Vec f0 = v_mul(F[0], inv_sqrt);
    const Vec f1 = v_mul(F[1], inv_sqrt);
    const Vec f2 = v_mul(F[2], inv_sqrt);

    const Vec nrpa = v_neg(rpa);
    const Vec wpx = v_mul(nrpa, p.pq_x);
    const Vec wpy = v_mul(nrpa, p.pq_y);
    const Vec wpz = v_mul(nrpa, p.pq_z);
    const Vec wqx = v_mul(rqa, p.pq_x);
    const Vec wqy = v_mul(rqa, p.pq_y);
    const Vec wqz = v_mul(rqa, p.pq_z);

    acc_s[0] = v_fmadd(p.pref, v_fmadd(p.qc_x, f0, v_mul(wqx, f1)), acc_s[0]);
    acc_s[1] = v_fmadd(p.pref, v_fmadd(p.qc_y, f0, v_mul(wqy, f1)), acc_s[1]);
    acc_s[2] = v_fmadd(p.pref, v_fmadd(p.qc_z, f0, v_mul(wqz, f1)), acc_s[2]);

    const Vec px0 = v_fmadd(p.pa_x, f0, v_mul(wpx, f1));
    const Vec py0 = v_fmadd(p.pa_y, f0, v_mul(wpy, f1));
    const Vec pz0 = v_fmadd(p.pa_z, f0, v_mul(wpz, f1));
    const Vec px1 = v_fmadd(p.pa_x, f1, v_mul(wpx, f2));
    const Vec py1 = v_fmadd(p.pa_y, f1, v_mul(wpy, f2));
    const Vec pz1 = v_fmadd(p.pa_z, f1, v_mul(wpz, f2));
    const Vec haa_f1 = v_mul(haa, f1);

    acc_p[0] = v_fmadd(pref_p, v_fmadd(p.qc_x, px0, v_fmadd(wqx, px1, haa_f1)), acc_p[0]);
    acc_p[1] = v_fmadd(pref_p, v_fmadd(p.qc_y, px0, v_mul(wqy, px1)), acc_p[1]);
    acc_p[2] = v_fmadd(pref_p, v_fmadd(p.qc_z, px0, v_mul(wqz, px1)), acc_p[2]);

    acc_p[3] = v_fmadd(pref_p, v_fmadd(p.qc_x, py0, v_mul(wqx, py1)), acc_p[3]);
    acc_p[4] = v_fmadd(pref_p, v_fmadd(p.qc_y, py0, v_fmadd(wqy, py1, haa_f1)), acc_p[4]);
    acc_p[5] = v_fmadd(pref_p, v_fmadd(p.qc_z, py0, v_mul(wqz, py1)), acc_p[5]);

    acc_p[6] = v_fmadd(pref_p, v_fmadd(p.qc_x, pz0, v_mul(wqx, pz1)), acc_p[6]);
    acc_p[7] = v_fmadd(pref_p, v_fmadd(p.qc_y, pz0, v_mul(wqy, pz1)), acc_p[7]);
    acc_p[8] = v_fmadd(pref_p, v_fmadd(p.qc_z, pz0, v_fmadd(wqz, pz1, haa_f1)), acc_p[8]);
}}

// Case 3: E_MAX=2 (X=p), KET=0 (ss) -> acc_s[3] (p|s), acc_p[9] (pd|s)
static void sp_vrr_e2_ss_accum(const PrimLaneBatch& p, Vec pref_p,
                               Vec* __restrict__ acc_s, Vec* __restrict__ acc_p) {{
    const Vec d2 = v_fmadd(p.pq_x, p.pq_x, v_fmadd(p.pq_y, p.pq_y, v_mul(p.pq_z, p.pq_z)));
    const BoysScale<2> scale(v_mul(v_mul(p.p, p.q), d2), v_add(p.p, p.q));
    Vec F[3];
    scale.eval(F);
    const Vec inv_sqrt = scale.root, inv_sum = scale.inv;
    const Vec rpa = v_mul(p.q, inv_sum);
    const Vec hp = p.h2p;
    const Vec hp_rpa = v_mul(hp, rpa);
    const Vec f0 = v_mul(F[0], inv_sqrt);
    const Vec f1 = v_mul(F[1], inv_sqrt);
    const Vec f2 = v_mul(F[2], inv_sqrt);

    const Vec nrpa = v_neg(rpa);
    const Vec wpx = v_mul(nrpa, p.pq_x);
    const Vec wpy = v_mul(nrpa, p.pq_y);
    const Vec wpz = v_mul(nrpa, p.pq_z);

    const Vec px0 = v_fmadd(p.pa_x, f0, v_mul(wpx, f1));
    const Vec py0 = v_fmadd(p.pa_y, f0, v_mul(wpy, f1));
    const Vec pz0 = v_fmadd(p.pa_z, f0, v_mul(wpz, f1));
    const Vec px1 = v_fmadd(p.pa_x, f1, v_mul(wpx, f2));
    const Vec py1 = v_fmadd(p.pa_y, f1, v_mul(wpy, f2));
    const Vec pz1 = v_fmadd(p.pa_z, f1, v_mul(wpz, f2));
    const Vec diag0 = v_fnmadd(hp_rpa, f1, v_mul(hp, f0));

    acc_s[0] = v_fmadd(p.pref, px0, acc_s[0]);
    acc_s[1] = v_fmadd(p.pref, py0, acc_s[1]);
    acc_s[2] = v_fmadd(p.pref, pz0, acc_s[2]);

    acc_p[0] = v_fmadd(pref_p, px0, acc_p[0]);
    acc_p[1] = v_fmadd(pref_p, py0, acc_p[1]);
    acc_p[2] = v_fmadd(pref_p, pz0, acc_p[2]);
    acc_p[3] = v_fmadd(pref_p, v_fmadd(p.pa_x, px0, v_fmadd(wpx, px1, diag0)), acc_p[3]);
    acc_p[4] = v_fmadd(pref_p, v_fmadd(p.pa_x, py0, v_mul(wpx, py1)), acc_p[4]);
    acc_p[5] = v_fmadd(pref_p, v_fmadd(p.pa_x, pz0, v_mul(wpx, pz1)), acc_p[5]);
    acc_p[6] = v_fmadd(pref_p, v_fmadd(p.pa_y, py0, v_fmadd(wpy, py1, diag0)), acc_p[6]);
    acc_p[7] = v_fmadd(pref_p, v_fmadd(p.pa_y, pz0, v_mul(wpy, pz1)), acc_p[7]);
    acc_p[8] = v_fmadd(pref_p, v_fmadd(p.pa_z, pz0, v_fmadd(wpz, pz1, diag0)), acc_p[8]);
}}

// Cases 2, 4, 5: General OS VRR helper for (E_MAX, F_MAX) in {{(1,2), (2,1), (2,2)}}
template <int E_MAX, int F_MAX>
static void sp_vrr_gen_accum(const PrimLaneBatch& p, Vec pref_p,
                             Vec* __restrict__ acc_s, Vec* __restrict__ acc_p) {{
    constexpr int M_MAX = E_MAX + F_MAX;
    constexpr int NE_ALL = (E_MAX == 1) ? 4 : 10;

    const Vec half = v_set1(0.5);
    const Vec d2 = v_fmadd(p.pq_x, p.pq_x, v_fmadd(p.pq_y, p.pq_y, v_mul(p.pq_z, p.pq_z)));
    const BoysScale<M_MAX> scale(v_mul(v_mul(p.p, p.q), d2), v_add(p.p, p.q));
    Vec F[M_MAX + 1];
    scale.eval(F);
    const Vec inv_sqrt = scale.root, inv_sum = scale.inv;
    const Vec rpa = v_mul(p.q, inv_sum);
    const Vec rqa = v_mul(p.p, inv_sum);
    const Vec haa = v_mul(half, inv_sum);
    const Vec haa2 = v_add(haa, haa);
    const Vec hp = p.h2p;
    const Vec hp_rpa = v_mul(hp, rpa);
    const Vec hq = p.h2q;
    const Vec hq_rqa = v_mul(hq, rqa);
    for (int m = 0; m <= M_MAX; ++m) F[m] = v_mul(F[m], inv_sqrt);

    const Vec nrpa = v_neg(rpa);
    const Vec wp[3] = {{v_mul(nrpa, p.pq_x), v_mul(nrpa, p.pq_y), v_mul(nrpa, p.pq_z)}};
    const Vec wq[3] = {{v_mul(rqa, p.pq_x), v_mul(rqa, p.pq_y), v_mul(rqa, p.pq_z)}};
    const Vec pa[3] = {{p.pa_x, p.pa_y, p.pa_z}};
    const Vec qc[3] = {{p.qc_x, p.qc_y, p.qc_z}};

    Vec B[M_MAX + 1][NE_ALL];
    #pragma GCC unroll 5
    for (int m = 0; m <= M_MAX; ++m) B[m][0] = F[m];
    #pragma GCC unroll 4
    for (int m = 0; m <= M_MAX - 1; ++m) {{
        #pragma GCC unroll 3
        for (int ax = 0; ax < 3; ++ax) {{
            B[m][1 + ax] = v_fmadd(pa[ax], B[m][0], v_mul(wp[ax], B[m + 1][0]));
        }}
    }}
    if constexpr (E_MAX == 2) {{
        #pragma GCC unroll 3
        for (int m = 0; m <= F_MAX; ++m) {{
            const Vec diag = v_fnmadd(hp_rpa, B[m + 1][0], v_mul(hp, B[m][0]));
            B[m][4] = v_fmadd(pa[0], B[m][1], v_fmadd(wp[0], B[m + 1][1], diag));
            B[m][5] = v_fmadd(pa[0], B[m][2], v_mul(wp[0], B[m + 1][2]));
            B[m][6] = v_fmadd(pa[0], B[m][3], v_mul(wp[0], B[m + 1][3]));
            B[m][7] = v_fmadd(pa[1], B[m][2], v_fmadd(wp[1], B[m + 1][2], diag));
            B[m][8] = v_fmadd(pa[1], B[m][3], v_mul(wp[1], B[m + 1][3]));
            B[m][9] = v_fmadd(pa[2], B[m][3], v_fmadd(wp[2], B[m + 1][3], diag));
        }}
    }}

    static constexpr int kDownIdx[10][3] = {{
        {{-1, -1, -1}},
        {{ 0, -1, -1}}, {{-1,  0, -1}}, {{-1, -1,  0}},
        {{ 1, -1, -1}}, {{ 2,  1, -1}}, {{ 3, -1,  1}}, {{-1,  2, -1}}, {{-1,  3,  2}}, {{-1, -1,  3}}
    }};
    static constexpr int kDownMul[10][3] = {{
        {{0, 0, 0}},
        {{1, 0, 0}}, {{0, 1, 0}}, {{0, 0, 1}},
        {{2, 0, 0}}, {{1, 1, 0}}, {{1, 0, 1}}, {{0, 2, 0}}, {{0, 1, 1}}, {{0, 0, 2}}
    }};

    if constexpr (F_MAX == 1) {{
        #pragma GCC unroll 9
        for (int ie = 0; ie < 9; ++ie) {{
            const int e = 1 + ie;
            #pragma GCC unroll 3
            for (int f = 0; f < 3; ++f) {{
                Vec v = v_fmadd(qc[f], B[0][e], v_mul(wq[f], B[1][e]));
                const int dm = kDownMul[e][f];
                if (dm == 1) v = v_fmadd(haa, B[1][kDownIdx[e][f]], v);
                else if (dm == 2) v = v_fmadd(haa2, B[1][kDownIdx[e][f]], v);
                if (ie < 3) acc_s[ie * 3 + f] = v_fmadd(p.pref, v, acc_s[ie * 3 + f]);
                acc_p[ie * 3 + f] = v_fmadd(pref_p, v, acc_p[ie * 3 + f]);
            }}
        }}
        return;
    }}

    constexpr int N_P1_SAVE = (E_MAX == 1) ? 1 : 4;
    Vec P1_1[N_P1_SAVE][3];
    #pragma GCC unroll 4
    for (int e = 0; e < N_P1_SAVE; ++e) {{
        #pragma GCC unroll 3
        for (int ax = 0; ax < 3; ++ax) {{
            Vec v = v_fmadd(qc[ax], B[1][e], v_mul(wq[ax], B[2][e]));
            const int dm = kDownMul[e][ax];
            if (dm == 1) v = v_fmadd(haa, B[2][kDownIdx[e][ax]], v);
            else if (dm == 2) v = v_fmadd(haa2, B[2][kDownIdx[e][ax]], v);
            P1_1[e][ax] = v;
        }}
    }}

    static constexpr int kDax1[6] = {{0, 0, 0, 1, 1, 2}};
    static constexpr int kDax2[6] = {{0, 1, 2, 1, 2, 2}};
    constexpr int E_BEG = (E_MAX == 1) ? 0 : 1;
    #pragma GCC unroll 9
    for (int e = E_BEG; e < NE_ALL; ++e) {{
        Vec p0[3], p1[3];
        #pragma GCC unroll 3
        for (int ax = 0; ax < 3; ++ax) {{
            Vec v0 = v_fmadd(qc[ax], B[0][e], v_mul(wq[ax], B[1][e]));
            const int dm = kDownMul[e][ax];
            if (dm == 1) v0 = v_fmadd(haa, B[1][kDownIdx[e][ax]], v0);
            else if (dm == 2) v0 = v_fmadd(haa2, B[1][kDownIdx[e][ax]], v0);
            p0[ax] = v0;
            if (e < N_P1_SAVE) {{
                p1[ax] = P1_1[e][ax];
            }} else {{
                Vec v1 = v_fmadd(qc[ax], B[1][e], v_mul(wq[ax], B[2][e]));
                if (dm == 1) v1 = v_fmadd(haa, B[2][kDownIdx[e][ax]], v1);
                else if (dm == 2) v1 = v_fmadd(haa2, B[2][kDownIdx[e][ax]], v1);
                p1[ax] = v1;
            }}
        }}
        const Vec kdiag = v_fnmadd(hq_rqa, B[1][e], v_mul(hq, B[0][e]));
        if constexpr (E_MAX == 1) {{
            if (e == 0) {{
                #pragma GCC unroll 3
                for (int f = 0; f < 3; ++f) acc_s[f] = v_fmadd(p.pref, p0[f], acc_s[f]);
                #pragma GCC unroll 6
                for (int d = 0; d < 6; ++d) {{
                    const int a1 = kDax1[d], a2 = kDax2[d];
                    Vec v = v_fmadd(qc[a1], p0[a2], v_mul(wq[a1], p1[a2]));
                    if (a1 == a2) v = v_add(v, kdiag);
                    acc_s[3 + d] = v_fmadd(p.pref, v, acc_s[3 + d]);
                }}
            }} else {{
                const int ie = e - 1;
                #pragma GCC unroll 3
                for (int f = 0; f < 3; ++f) acc_p[ie * 9 + f] = v_fmadd(pref_p, p0[f], acc_p[ie * 9 + f]);
                #pragma GCC unroll 6
                for (int d = 0; d < 6; ++d) {{
                    const int a1 = kDax1[d], a2 = kDax2[d];
                    Vec v = v_fmadd(qc[a1], p0[a2], v_mul(wq[a1], p1[a2]));
                    if (a1 == a2) v = v_add(v, kdiag);
                    const int dm = kDownMul[e][a1];
                    if (dm == 1) v = v_fmadd(haa, P1_1[kDownIdx[e][a1]][a2], v);
                    acc_p[ie * 9 + 3 + d] = v_fmadd(pref_p, v, acc_p[ie * 9 + 3 + d]);
                }}
            }}
        }} else {{
            const int ie = e - 1;
            if (ie < 3) {{
                #pragma GCC unroll 3
                for (int f = 0; f < 3; ++f) {{
                    acc_s[ie * 9 + f] = v_fmadd(p.pref, p0[f], acc_s[ie * 9 + f]);
                    acc_p[ie * 9 + f] = v_fmadd(pref_p, p0[f], acc_p[ie * 9 + f]);
                }}
                #pragma GCC unroll 6
                for (int d = 0; d < 6; ++d) {{
                    const int a1 = kDax1[d], a2 = kDax2[d];
                    Vec v = v_fmadd(qc[a1], p0[a2], v_mul(wq[a1], p1[a2]));
                    if (a1 == a2) v = v_add(v, kdiag);
                    const int dm = kDownMul[e][a1];
                    if (dm == 1) v = v_fmadd(haa, P1_1[kDownIdx[e][a1]][a2], v);
                    acc_s[ie * 9 + 3 + d] = v_fmadd(p.pref, v, acc_s[ie * 9 + 3 + d]);
                    acc_p[ie * 9 + 3 + d] = v_fmadd(pref_p, v, acc_p[ie * 9 + 3 + d]);
                }}
            }} else {{
                #pragma GCC unroll 3
                for (int f = 0; f < 3; ++f) acc_p[ie * 9 + f] = v_fmadd(pref_p, p0[f], acc_p[ie * 9 + f]);
                #pragma GCC unroll 6
                for (int d = 0; d < 6; ++d) {{
                    const int a1 = kDax1[d], a2 = kDax2[d];
                    Vec v = v_fmadd(qc[a1], p0[a2], v_mul(wq[a1], p1[a2]));
                    if (a1 == a2) v = v_add(v, kdiag);
                    const int dm = kDownMul[e][a1];
                    if (dm == 1) v = v_fmadd(haa, P1_1[kDownIdx[e][a1]][a2], v);
                    else if (dm == 2) v = v_fmadd(haa2, P1_1[kDownIdx[e][a1]][a2], v);
                    acc_p[ie * 9 + 3 + d] = v_fmadd(pref_p, v, acc_p[ie * 9 + 3 + d]);
                }}
            }}
        }}
    }}
}}

const SpAccumFn kSpAccumKernels[6] = {{
    sp_vrr_e1_ss_accum,
    sp_vrr_e1_ps_accum,
    sp_vrr_gen_accum<1, 2>,
    sp_vrr_e2_ss_accum,
    sp_vrr_gen_accum<2, 1>,
    sp_vrr_gen_accum<2, 2>
}};

}} // namespace {ns}
"""
    with open(out_path, "w") as f:
        f.write(content)


def gen_pair_hrr_vec_hdr(out_path):
    """Emit ISA-agnostic Vec pair_hrr_vec_<la><lb> helpers (included inside jk_avx2 / jk_avx512)."""
    lines = []
    w = lines.append
    w("// Auto-generated by gen_kernels.py — Cross-quartet SIMD Vec pair HRR (included inside jk_avx2 / jk_avx512)")
    w("#pragma once")
    w("")
    for la, lb in [(1, 1), (2, 1), (2, 2), (3, 1), (3, 2), (3, 3)]:
        in_sz, tot_sz, out_slots, steps = build_pair_hrr_steps(la, lb)
        tag = f"{la}{lb}"
        out_map = {os_idx: idx for idx, os_idx in enumerate(out_slots)}
        # Verify no output slot is read by a later step
        used_as_input = set()
        for _, ps, ss, _ in steps:
            used_as_input.add(ps)
            used_as_input.add(ss)
        assert not (used_as_input & set(out_map.keys())), f"HRR {tag} output reused as input"

        # Allow direct access to the columns of the ket result for d and f shells.
        strided = la >= 2
        step = " * stride" if strided else ""
        param = ", int stride = 1" if strided else ""

        def ref(slot):
            return f"in_e[{slot}{step}]" if slot < in_sz else f"t{slot}"

        w(f"static inline void pair_hrr_vec_{tag}(const Vec* __restrict__ in_e, const Vec AB[3], Vec* __restrict__ out_ab{param}) {{")
        w("    const Vec ab0 = AB[0], ab1 = AB[1], ab2 = AB[2];")
        w("    (void)ab0; (void)ab1; (void)ab2;")
        for dst, ps, ss, ax in steps:
            expr = f"v_fmadd(ab{ax}, {ref(ss)}, {ref(ps)})"
            if dst in out_map:
                w(f"    out_ab[{out_map[dst]}] = {expr};")
            else:
                w(f"    const Vec t{dst} = {expr};")
        w("}")
        w("")
    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    gen_dir = os.path.join(base_dir, "generated")
    os.makedirs(gen_dir, exist_ok=True)

    gen_pair_hrr_avx2_hdr(os.path.join(gen_dir, "pair_hrr_avx2.h"))
    gen_pair_hrr_vec_hdr(os.path.join(gen_dir, "pair_hrr_vec.h"))
    gen_hgp_tu(os.path.join(gen_dir, "hgp_avx2.cpp"), 4)
    gen_hgp_tu(os.path.join(gen_dir, "hgp_avx512.cpp"), 8)
    gen_rys_tus(os.path.join(gen_dir, "rys_avx2_0.cpp"), os.path.join(gen_dir, "rys_avx2_1.cpp"), 4)
    gen_rys_tus(os.path.join(gen_dir, "rys_avx512_0.cpp"), os.path.join(gen_dir, "rys_avx512_1.cpp"), 8)
    gen_sp_tu(os.path.join(gen_dir, "sp_avx2.cpp"), 4)
    gen_sp_tu(os.path.join(gen_dir, "sp_avx512.cpp"), 8)
    print("Generated all kernel headers and C++ TUs successfully.")


if __name__ == "__main__":
    main()
