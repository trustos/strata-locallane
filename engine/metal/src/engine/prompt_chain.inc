// metal/src/engine/prompt_chain.inc (included by window.cpp) - the prompt through mac-kern's prompt kernels
// (metal/tests/prompt_chain.cpp's chain, 6f6c555b), into the decode window's own state: chunks of C rows, every
// dense matrix dequantized to fp16 and multiplied on the matrix units, the routed experts as grouped GEMMs, the GDN
// state by the parallel prompt scan, QSA K/V and indexer keys into the window's caches.  Added for the engine:
// the PLE block after layer 0 (GEMMs + msl/ple.metal), every row's final residual (the drafter's prompt rows), the
// window's history parity, RoPE table and pending fold.  No head: the last prompt token runs as a decode window.
//
// The 8-row-window prompt path stays as the fallback: STRATA_METAL_PROMPT=window, and prompts shorter than
// STRATA_METAL_PROMPT_MIN rows (default 32).  STRATA_METAL_PROMPT_CHUNK = C (default 2048).  The kernel variants
// follow prompt_chain's defaults: matrix-unit register operands where the GPU has the M5's right-input layout
// (COOP_K4, function constant 7), else the older expert and attention kernels (the M4).

namespace {
constexpr int PC_QB = G_BUD, PC_QCHUNKS = G_QCHUNKS, PC_TM = 16;
struct PcDqArgs { uint32_t n_in, n_out, row_bytes, perm; };
struct PcGemmArgs { int M, N, K, pad; };
struct PcEpiArgs { uint32_t n_tok, n_embd, hc, hc_lr; };
struct PcGdnPArgs { uint32_t n_tok, h_k, h_v, channels; float eps; uint32_t f32; };
struct PcMmPlanArgs { uint32_t n_ent, topk, n_expert, tm, n_blocks, gu_gx, dn_gx; };   // moe_mm.metal's MmPlanArgs
struct PcMmArgs { uint64_t gate_off, up_off, down_off, gu_stride, d_stride; uint32_t gu_row, d_row, n_embd, n_ff; };
struct PcMmGroupArgs { uint32_t n_expert, tm, sg, dsg; };
// the dense tensors the converter writes in the rotated domain with qwen4exp.dense_rot (qwen4_strata_to_gguf.py ROT_NAMES)
bool pc_rotated(const std::string& name) {
    static const char* const k[] = {"attn_qkv.weight", "attn_gate.weight", "ssm_out.weight", "ssm_alpha.weight", "ssm_beta.weight", "attn_q.weight", "attn_k.weight",
                                    "attn_v.weight", "attn_output.weight", "indexer.q_proj.weight", "indexer.k_proj.weight", "ffn_gate_inp.weight",
                                    "ffn_gate_inp_shexp.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"};
    const size_t dot = name.find('.', 4);   // "blk.N."
    if (name.compare(0, 4, "blk.") != 0 || dot == std::string::npos) return false;
    const std::string tail = name.substr(dot + 1);
    for (const char* e : k)
        if (tail == e) return true;
    return false;
}
int pc_unit_of(int t) {
    return t == ref::Q2_0 || t == ref::NVFP4 || t == ref::IQ3_S || t == ref::BF16 || t == ref::F32 || t == 18 || t == 16 || t == 17 || t == 22 ? 16 : 32;
}
// R1 (docs/METAL_READ_SPEC.md): STRATA_METAL_PLE_AHEAD=1 reads the next piece's PLE rows on a helper thread while the
// GPU runs this piece; =check also reads them the normal way, compares the two byte for byte and fails the read on any
// difference (the normal rows are the ones used).  Unset or 0: off, nothing allocated, today's path.
int ple_ahead_mode() {
    static const int m = [] {
        const char* v = std::getenv("STRATA_METAL_PLE_AHEAD");
        int x = ple_ahead_mode_of(v);
        if (x < 0) {
            std::fprintf(stderr, "strata metal: STRATA_METAL_PLE_AHEAD=%s is not 0, 1 or check: off\n", v);
            x = 0;
        }
        if (x > 0)
            std::fprintf(stderr, "strata metal: STRATA_METAL_PLE_AHEAD=%s: a prompt piece's PLE rows are read while the GPU "
                                 "runs the piece before it%s\n", v,
                         x == 2 ? " (check: also read the normal way and compared byte for byte)" : "");
        return x;
    }();
    return m;
}
// Read study 2 (docs/METAL_READ2_SPEC.md), each opt-in and bit-identical: unset (or anything but "1") = 4059b91's path.
//   R9  STRATA_METAL_QSA_KVH=1      a QSA layer's int8 K/V decoded to fp16 once a piece (qsa_kv_h), qsa_attn_mm reads
//                                   the halves (function constant 9); needs the M5's layout (COOP_K4), else ignored
//   M1  STRATA_METAL_QSA_MERGE_H=1  the prompt path's merge writes attn_output's fp16 operand directly (qsa_merge_h)
//                                   instead of qsa_merge's five planes and act_f16; the decode path keeps qsa_merge
bool pc_env_on(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && std::strcmp(v, "1") == 0;
}
bool pc_qsa_kvh() { static const bool on = pc_env_on("STRATA_METAL_QSA_KVH"); return on; }
bool pc_qsa_merge_h() { static const bool on = pc_env_on("STRATA_METAL_QSA_MERGE_H"); return on; }
//   R1b STRATA_METAL_PLE_FIRST=1    a read's first piece (no piece before it to hide its PLE rows, R1): while slots
//                                   decode, the driver names it first (window_prompt_first) and runs their windows
//                                   while a helper reads its rows on its own table (PleFirst, ple_ahead.h); Direct I/O
//                                   only (the file from window_ple_path)
bool pc_ple_first() { static const bool on = pc_env_on("STRATA_METAL_PLE_FIRST"); return on; }
//   Q1  STRATA_METAL_QSA_ROWS=R     a QSA layer's indexer scores, picks, attention and merge run over the piece's rows
//                                   R at a time (a multiple of 16, at least 64), so the split-attention partials and the
//                                   scores are made for R rows, not the piece's (817 + 262 KB a row at 262k cells); every
//                                   row's arithmetic is unchanged (window.cpp's QS sub-blocks do the same).  XQ is made
//                                   only without M1.  Unset or 0: the whole piece at once
int pc_qsa_rows() {
    static const int r = [] {
        const char* v = std::getenv("STRATA_METAL_QSA_ROWS");
        const int x = v ? std::atoi(v) : 0;
        if (x != 0 && (x < 64 || x % 16 != 0)) {
            std::fprintf(stderr, "strata metal: STRATA_METAL_QSA_ROWS=%s is not a multiple of 16 of at least 64: off\n", v);
            return 0;
        }
        if (x != 0 && !pc_qsa_merge_h()) {
            std::fprintf(stderr, "strata metal: STRATA_METAL_QSA_ROWS=%s needs STRATA_METAL_QSA_MERGE_H=1: off\n", v);
            return 0;
        }
        return x;
    }();
    return r;
}
//   W1  STRATA_METAL_PROMPT_TM=64   the routed experts' row tiles (OX1, wide reads): 16 (mm_gu3, the default), 32 or 64
//                                   (mm_gu4 with TM / 16 subtiles: one weight decode for TM rows instead of 16; the
//                                   IQ-format decode bounds gate/up, so it pays where experts get many rows, 4,096-8,192
//                                   row pieces).  Down tiles TM x STRATA_METAL_PROMPT_DTN (64 at 16 rows; 32 or 64);
//                                   gate/up TM x STRATA_METAL_PROMPT_GTN columns (16 at 64 rows, else 32).
//                                   Every row's arithmetic is mm_gu3's / mm_down3's: answers unchanged.  M5 layout only
int pc_tm() {
    static const int t = [] {
        const char* v = std::getenv("STRATA_METAL_PROMPT_TM");
        const int x = v ? std::atoi(v) : PC_TM;
        if (x != 16 && x != 32 && x != 64) {
            std::fprintf(stderr, "strata metal: STRATA_METAL_PROMPT_TM=%s is not 16, 32 or 64: 16\n", v);
            return PC_TM;
        }
        return x;
    }();
    return t;
}
int pc_gtn(int tm) {   // gate/up's decoded columns a simdgroup: 64-row tiles at 32 spill (bench: 3x slower), so 16 there
    const char* v = std::getenv("STRATA_METAL_PROMPT_GTN");
    const int x = v ? std::atoi(v) : (tm == 64 ? 16 : 32);
    return x == 16 || x == 32 ? x : 32;
}
int pc_dtn(int tm) {
    const char* v = std::getenv("STRATA_METAL_PROMPT_DTN");
    const int x = v ? std::atoi(v) : (tm == 16 ? 64 : 32);
    return x == 32 || x == 64 ? x : 64;
}
//   D2  STRATA_METAL_QSA_1P=1       a QSA layer's attention in one pass (qsa_attn_1p: one threadgroup a token and kv head
//                                   over R9's fp16 rows, an online softmax over the 64-cell chunks, qsa_merge_h's finish),
//                                   no split-attention partials (their scratch not made) and no merge; needs R9 and M1
//                                   (so the M5's COOP_K4 layout).  The numbers change (one softmax pass, not 33 merged)
bool pc_qsa_1p() {
    static const bool on = [] {
        if (!pc_env_on("STRATA_METAL_QSA_1P")) return false;
        if (!pc_qsa_kvh() || !pc_qsa_merge_h()) {
            std::fprintf(stderr, "strata metal: STRATA_METAL_QSA_1P=1 needs STRATA_METAL_QSA_KVH=1 and STRATA_METAL_QSA_MERGE_H=1: off\n");
            return false;
        }
        return true;
    }();
    return on;
}
//   N1  STRATA_METAL_HC_BF16=1      the prompt residual R kept as bf16 from layer 1 to the final norm (gr_norm_hb; r_bf16
//                                   after layer 0's PLE block, r_f32 before the final norm), as the model's bf16 forward and
//                                   oMLX keep it: the HC norms move 36% fewer bytes.  The numbers change (judged run only)
bool pc_hc_bf16() { static const bool on = pc_env_on("STRATA_METAL_HC_BF16"); return on; }
//   G1  STRATA_METAL_PROMPT_GU6=MS,SG,DTN,DSG[,AL]   the routed experts' decode shared by a threadgroup (gap plan 11-03,
//                                   moe_mm_parity --v6 / --d6): row tiles of 16 * MS (replaces W1's TM); gate/up by
//                                   mm_gu6 (SG simdgroups on SG tiles of one expert, 32 columns, one decode a K step for
//                                   all of them), down by mm_down6 (DSG tiles, DTN columns; DTN,DSG = 0,0 keeps mm_down3 at
//                                   16 * MS rows); mm_group makes the groups.  AL 1: gate/up by mm_gu6a (the output staging
//                                   in the operand buffers' memory, 8 KB less a threadgroup), 2: mm_gu6a for IQ2_S only
//                                   (its 8 KB grid; in the 11-03 engine reads mm_gu6 lost to mm_gu4 on IQ2_S alone).
//                                   Every row's arithmetic is mm_gu4's / mm_down3's: answers unchanged.  M5 layout only
struct PcGu6 { bool on = false; int ms = 1, sg = 8, dtn = 64, dsg = 8, al = 0; };
const PcGu6& pc_gu6() {
    static const PcGu6 g = [] {
        PcGu6 r;
        const char* v = std::getenv("STRATA_METAL_PROMPT_GU6");
        if (!v || !*v || std::string(v) == "0") return r;
        int ms = 0, sg = 0, dtn = 0, dsg = 0, al = 0;
        const int nf = std::sscanf(v, "%d,%d,%d,%d,%d", &ms, &sg, &dtn, &dsg, &al);
        const bool ok = (nf == 4 || (nf == 5 && al >= 0 && al <= 2)) &&
                        ((ms == 1 && (sg == 4 || sg == 8)) || (ms == 2 && (sg == 2 || sg == 4 || sg == 8))) &&
                        ((dtn == 0 && dsg == 0) ||
                         (ms == 1 && ((dtn == 32 && (dsg == 4 || dsg == 8)) || (dtn == 64 && (dsg == 4 || dsg == 8 || dsg == 16)))) ||
                         (ms == 2 && dsg == 4 && (dtn == 32 || dtn == 64)));
        if (!ok) {
            std::fprintf(stderr, "strata metal: STRATA_METAL_PROMPT_GU6=%s is not a built MS,SG,DTN,DSG[,AL]: off\n", v);
            return r;
        }
        r.on = true; r.ms = ms; r.sg = sg; r.dtn = dtn; r.dsg = dsg; r.al = al;
        return r;
    }();
    return g;
}
//   PA1 STRATA_METAL_PROMPT_ALIAS=1 the scratch of a layer's GDN or QSA attention, of its routed and shared experts and of
//                                   layer 0's PLE block in one buffer (pc_setup: each phase's buffers from its start; ~0.45
//                                   MB a row less, gap plan 11-03): a layer runs its attention, then its experts (the PLE
//                                   block once, after layer 0's), in one serial encoder, each phase writing its scratch
//                                   before it reads it and handing its results on in the stream buffers.  The same
//                                   arithmetic on the same values: answers unchanged (pc_hash)
// PF8 (STRATA_METAL_PF_I8=1, kernels/dense_i8.metal; the idea of Qwental's --int8): a prompt chunk's large dense GEMMs
// (GDN qkv / gate / out, QSA q / out, the shared expert's gate / up / down, the PLE key / value) with 8-bit operands, a
// symmetric code per row made from the fp16 operands a chunk (no stored copy).  The router, the HC read, the small
// projections (k, v, the indexer, alpha, beta) stay fp16.  Changes the tokens: judged path.
static bool pc_pf_i8() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_METAL_PF_I8");
        const bool o = v && v[0] == '1' && v[1] == 0;
        if (o) std::fprintf(stderr, "strata metal: STRATA_METAL_PF_I8=1: the prompt chunks' large dense GEMMs with 8-bit operands\n");
        return o;
    }();
    return on;
}

bool pc_alias() { static const bool on = pc_env_on("STRATA_METAL_PROMPT_ALIAS"); return on; }
std::string g_ple_first_path;   // window_ple_path: the PLE table's file (Direct mode), empty when not told
}  // namespace

bool Window::coop_k4() {
    if (const char* e = std::getenv("COOP_K4")) return std::atoi(e) != 0;
    const int lib = cx_->compile({"mm_bench.metal"}, "#define NO_GGML_COMMON 1\n");
    mtl::Pipeline p = cx_->pipeline(lib, "coop_layout_16_64_32");
    mtl::Buffer out = cx_->alloc(4 * 3 * 32 * 128 * 4);
    mtl::Dispatch d;
    d.p = &p;
    d.args = {mtl::Arg::B(out)};
    d.tg[0] = 32;
    cx_->run({d});
    const int* o = out.as<int>();
    bool k4 = true;
    for (int l = 0; l < 32 && k4; ++l) {
        const int* q = o + l * 128 * 4;
        const int cap = q[2];
        for (int i = 0; i + 3 < cap && k4; i += 4)
            for (int j = 1; j < 4; ++j)
                if (q[(i + j) * 4] != q[i * 4] + j || q[(i + j) * 4 + 1] != q[i * 4 + 1]) { k4 = false; break; }
    }
    cx_->free(out);
    return k4;
}

bool Window::pc_setup(int C) {
    PromptBufs dry;   // W2's count (pc_count_ set): nothing is made; the bytes a setup from nothing allocates are added up
    PromptBufs& b = pc_count_ ? dry : pb_;
    if (b.C >= C) return true;
    const double t0 = now_ms();
    const bool first = !pc_count_ && b.C == 0;
    if (pc_count_) b.k4 = m5_layout();
    if (first) {
        using namespace strata_metal;
        auto cc = [&](const MslLib& L) { return cx_->compile(L.files, L.prelude); };
        MslLib lp = lib_prompt(kq_down_prelude(f_));
        if (std::find(lp.files.begin(), lp.files.end(), "dense_i8.metal") == lp.files.end())   // PF_I8's kernels (i8q, gemm_i8_*), after dense_mm.metal
            lp.files.insert(std::find(lp.files.begin(), lp.files.end(), "moe_mm.metal"), "dense_i8.metal");
        b.lib = cc(lp);
        b.lgdn = cc(lib_prompt_gdn());
        MslLib lq = lib_prompt_qsa();
        lq.prelude = geo::prelude() + qsa_defines();   // qsa_defines: NO_GGML_COMMON and QSA_K4 / QSA_V4 for 4-bit K/V
        b.lqsa = cc(lq);
        b.k4 = coop_k4();
    }
    // pc_chunk's GPU submissions complete before it returns. Only scratch buffers are replaced;
    // the window's KV, recurrent state and compiled libraries remain alive.
    for (auto& buffer : b.owned) cx_->free(buffer);
    if (b.pemb.ptr) cx_->free(b.pemb);   // not among b.owned: R1 / R1b swap it with their own rows' buffer (pc_chunk)
    const mtl::Buffer kvh_k = b.kvh_k, kvh_v = b.kvh_v;   // R9's scratch does not depend on the chunk: kept
    b = PromptBufs{b.lib, b.lgdn, b.lqsa, b.k4};   // (re)allocated below for the larger chunk
    // the v3 register-operand chain covers every expert type; the trellis trio (TQ2_T, TQK6, TQK7, 144-146) since the
    // LocalLane W4 / W8 decoders (bitwise the v2 kernels); STRATA_METAL_TQ_V3=0 keeps those on v2
    const int egt = T("blk.0.ffn_gate_exps.weight").type;
    b.v3e = b.k4 && (egt < 144 || egt >= 147 || tq_v3());
    b.kvh_k = kvh_k;
    b.kvh_v = kvh_v;
    b.C = C;
    const size_t MT = (size_t) C;
    const int MB = (int) max_cells_ / 4 + 2;
    // the expert GEMM tiles (prompt_chain's defaults): v3 gate/up 16,32,32,4 and down 16,64,32,2 with the M5 layout, else v2.
    // STRATA_PROMPT_GU / STRATA_PROMPT_DN = TM,TN,TK,SG override them (test tooling; TM = the plan's tile height, the same for both)
    b.gu3[0] = 16; b.gu3[1] = 32; b.gu3[2] = 32; b.gu3[3] = 4;
    b.dn3[0] = 16; b.dn3[1] = 64; b.dn3[2] = 32; b.dn3[3] = 2;
    if (const char* e = std::getenv("STRATA_PROMPT_GU")) std::sscanf(e, "%d,%d,%d,%d", &b.gu3[0], &b.gu3[1], &b.gu3[2], &b.gu3[3]);
    if (const char* e = std::getenv("STRATA_PROMPT_DN")) std::sscanf(e, "%d,%d,%d,%d", &b.dn3[0], &b.dn3[1], &b.dn3[2], &b.dn3[3]);
    if (!b.v3e) { b.gu3[0] = b.dn3[0] = PC_TM; }
    b.tm = b.gu3[0];
    // W1 / G1 (LocalLane): wider tiles (mm_gu4) pay only at 4,096+ rows (2,048: more padding, no gain); mm_gu6 / mm_down6 share the
    // decode at every piece size.  Either one decides the tiles; upstream's ragged tiles (mm_gu6r / mm_down6r) below otherwise
    const int tm_w = b.v3e && C >= 4096 ? pc_tm() : PC_TM;
    b.gu6 = b.v3e && pc_gu6().on;
    const bool lane_tiles = b.gu6 || tm_w != PC_TM;
    if (lane_tiles) {
        b.tm = b.gu6 ? 16 * pc_gu6().ms : tm_w;
        b.gu3[0] = b.tm; b.gu3[1] = b.tm == 16 ? 32 : pc_gtn(b.tm); b.gu3[2] = 32; b.gu3[3] = 4;
        b.dn3[0] = b.tm; b.dn3[1] = b.tm == 16 ? 64 : pc_dtn(b.tm); b.dn3[2] = 32; b.dn3[3] = 2;
    }
    if (first && b.gu6) {
        const PcGu6& g = pc_gu6();
        std::fprintf(stderr, "strata metal: STRATA_METAL_PROMPT_GU6=%d,%d,%d,%d,%d: the routed experts' gate/up by %s on %d-row tiles, "
                             "%d simdgroups a threadgroup; down by %s\n", g.ms, g.sg, g.dtn, g.dsg, g.al,
                     g.al == 1 ? "mm_gu6a" : g.al == 2 ? "mm_gu6a (IQ2_S) / mm_gu6" : "mm_gu6", b.tm, g.sg,
                     g.dsg ? "mm_down6" : "mm_down3");
    }
    if (b.v3e && !lane_tiles) {   // STRATA_PROMPT_V6=MS (default 4, 0 = off): ragged tiles, groups of MS (2..4) 16-row subtiles of one expert share the weight decode
        // the ragged-tile kernels exist for these expert types only (every layer's must be one of them)
        auto gu_ok = [](int t) { return t == ref::Q2_K || t == ref::Q3_K || t == ref::Q4_K || t == ref::Q5_K || t == ref::Q6_K || t == ref::Q8_0 ||
                                        t == ref::IQ3_XXS || t == ref::IQ2_S || t == ref::IQ4_XS || t == ref::IQ3_S || t == ref::IQ2_XS || t == ref::IQ2_XXS ||
                                        t == ref::NVFP4; };
        auto dn_ok = [](int t) { return t == ref::Q5_1 || t == ref::Q8_0 || t == ref::Q5_0 || t == ref::IQ4_NL || t == ref::Q2_0 || t == ref::IQ3_XXS ||
                                        t == ref::NVFP4 || t == ref::Q2_K || t == ref::Q4_K || t == ref::Q5_K || t == ref::Q6_K || t == ref::Q3_K ||
                                        t == ref::IQ4_XS || t == ref::IQ3_S; };   // (the last seven: Q4-KQ, UD downs at widths divisible by 256)
        bool types_ok = true;
        for (int l = 0; l < G_NL && types_ok; ++l) {
            const std::string bl = "blk." + std::to_string(l) + ".";
            types_ok = gu_ok(T(bl + "ffn_gate_exps.weight").type) && gu_ok(T(bl + "ffn_up_exps.weight").type) && dn_ok(T(bl + "ffn_down_exps.weight").type);
        }
        const char* e6 = std::getenv("STRATA_PROMPT_V6");
        const int ms = types_ok ? (e6 ? std::atoi(e6) : 4) : 0;   // on by default (STRATA_PROMPT_V6=0 off, 2..4 = the group size)
        if (ms >= 2) {
            b.v6 = true; b.ms = std::min(ms, 4); b.tm = 16; b.gu3[0] = b.dn3[0] = 16;
            if (!std::getenv("STRATA_PROMPT_GU")) { b.gu3[1] = 16; b.gu3[2] = 32; b.gu3[3] = 4; }   // measured (moe_mm_parity, T 2048): the accumulators of MS subtiles x gate/up need the narrow tile
            if (!std::getenv("STRATA_PROMPT_DN")) { b.dn3[1] = 32; b.dn3[2] = 32; b.dn3[3] = 4; }
        }
    }
    // the .strata experts on the matrix units (q4m_mm.metal): the ragged-tile plan of v6, tiles gate/up 16,32,4 and down 32,32,4 (Q4M_PF_MM=0: the pair kernels;
    // Q4M_PF_MS = the group size 2..4; Q4M_PF_GU / Q4M_PF_DN = TN,TK,SG)
    if (sx_on_ && b.k4 && !(std::getenv("Q4M_PF_MM") && std::string(std::getenv("Q4M_PF_MM")) == "0")) {
        b.sxmm = true; b.v3e = true; b.v6 = true;
        {   // hi/lo activations: on by default for Balanced (its golden KL is +9.2 % hi only, +8.1 % hi/lo; the band is +-10 %), off elsewhere (+20 % of the expert time, no gain there); Q4M_PF_HL=0/1 forces
            const auto ti = f_.meta_str.find("qwen4exp.strata_tier");
            const bool hl_def = ti != f_.meta_str.end() && ti->second == "balanced";
            b.sxhl = std::getenv("Q4M_PF_HL") ? std::atoi(std::getenv("Q4M_PF_HL")) != 0 : hl_def;
        }
        b.ms = std::getenv("Q4M_PF_MS") ? std::max(2, std::min(4, std::atoi(std::getenv("Q4M_PF_MS")))) : 4;
        b.tm = 16; b.gu3[0] = b.dn3[0] = 16;
        b.gu3[1] = 16; b.gu3[2] = 32; b.gu3[3] = 4;
        b.dn3[1] = 32; b.dn3[2] = 32; b.dn3[3] = 4;
        if (const char* e = std::getenv("Q4M_PF_GU")) std::sscanf(e, "%d,%d,%d", &b.gu3[1], &b.gu3[2], &b.gu3[3]);
        if (const char* e = std::getenv("Q4M_PF_DN")) std::sscanf(e, "%d,%d,%d", &b.dn3[1], &b.dn3[2], &b.dn3[3]);
        if (lmm_ < 0) {   // the only library of the .strata chain that holds an MPP kernel: compiled here, behind b.k4 (macOS 26, the M5 layout), never on a Mac without MPP
            const strata_metal::MslLib L = strata_metal::lib_q4m_mm();
            lmm_ = cx_->compile(L.files, L.prelude);
        }
    } else if (sx_on_) {
        // Apple M1-M4 (!b.k4): simdgroup_half8x8 matrix-unit prompt kernels in lsx_ (q4m_moe.metal, no MPP dependency).
        // Explicit Q4M_PF_SG=0/1 wins; otherwise active under STRATA_Q4_ARCH=1 (disabled in exact mode unless Q4M_PF_HL=1 / Q4M_HL=1).
        const char* hl_e = std::getenv("Q4M_PF_HL");
        if (!hl_e || !hl_e[0]) hl_e = std::getenv("Q4M_HL");
        const bool hl_explicit_on = hl_e && hl_e[0] && std::atoi(hl_e) != 0;
        if (strata::core::q4_arch_flag("Q4M_PF_SG", /*lossy=*/!hl_explicit_on)) {
            b.sxsg = true;
            const auto ti = f_.meta_str.find("qwen4exp.strata_tier");
            const bool hl_def = ti != f_.meta_str.end() && ti->second == "balanced";
            b.sxhl = (hl_e && hl_e[0]) ? (std::atoi(hl_e) != 0) : hl_def;
            b.tm = 16; b.gu3[0] = b.dn3[0] = 16;
        }
    }
    if (b.dn3[0] != b.tm) { std::fprintf(stderr, "strata metal: STRATA_PROMPT_GU/DN tile heights differ: using %d for both\n", b.tm); b.dn3[0] = b.tm; }
    b.maxrows = (int) MT * TOPK + nexp_ * b.tm;
    const int nblk_max = ((int) MT * TOPK + 1023) / 1024;
    // W2's count adds the bytes up and makes nothing; else the buffer is the chunk's own scratch, freed at the next larger setup
    auto A = [&](size_t n) {
        if (pc_count_) { *pc_count_ += n; return mtl::Buffer{}; }
        mtl::Buffer buffer = cx_->alloc(n);
        b.owned.push_back(buffer);
        return buffer;
    };
    auto K = [&](size_t n) {   // counted the same, but not the next setup's to free with b.owned
        if (pc_count_) { *pc_count_ += n; return mtl::Buffer{}; }
        return cx_->alloc(n);
    };
    auto F32 = [&](size_t n) { return A(4 * n); };
    auto F16 = [&](size_t n) { return A(2 * n); };
    // PA1 (pc_alias): S* buffers are a phase's scratch - a GDN layer's, a QSA layer's, the routed experts', layer 0's PLE
    // block's - laid out from the start of one shared buffer, phase by phase; the others keep memory of their own
    const bool al = pc_alias() && !pc_noalias_;
    enum { GDN, QSA, MOE, PLE, NPH };
    std::vector<std::tuple<mtl::Buffer*, int, size_t>> pend;
    auto S = [&](mtl::Buffer& d, int ph, size_t n) { if (al) pend.emplace_back(&d, ph, n); else d = A(n); };
    auto S32 = [&](mtl::Buffer& d, int ph, size_t n) { S(d, ph, 4 * n); };
    auto S16 = [&](mtl::Buffer& d, int ph, size_t n) { S(d, ph, 2 * n); };
    // the stream (read across the phases and the layers), the buffers the host writes or reads (meta, pemb, normW) and
    // Wout (both attention kinds write it): their own memory
    b.R = F32(MT * HC * N); if (mtp_ovl_ && mtp_on_) b.R2 = F32(MT * HC * N); b.bo = F32(MT * N); b.inj[0] = F32(MT * HC); b.inj[1] = F32(MT * HC); b.xn = F32(MT * HC * N);
    if (pc_hc_bf16()) b.Rb = F16(MT * HC * N);   // bf16, the size of fp16
    b.xnh = F16(MT * HC * N); b.V = F32(MT * (LR + HC)); b.loh = F16(MT * LR); b.mixed = F32(MT * N); b.mixh = F16(MT * N);
    b.meta = A(128);
    b.WD = F16((size_t) (LR + HC) * HC * N); b.WU = F16((size_t) HC * N * LR); b.Wout = F16((size_t) N * G_QOUT);
    b.pemb = K(4 * MT * N); b.normW = F32(MT * G_HCD);
    {   // upstream 12-12 (pr2.4), both opt-in: the WY chunked GDN prompt scan and rotated fp16 activations
        auto flag_on = [](const char* name) {
            if (const char* e = std::getenv(name); e && e[0]) return std::atoi(e) != 0;
            if (const char* a = std::getenv("STRATA_Q4_ARCH"); a && a[0]) return std::atoi(a) != 0;
            return false;
        };
        b.gwy = std::getenv("Q4M_GDN_WY") != nullptr && std::atoi(std::getenv("Q4M_GDN_WY")) != 0;
        b.rot_act = rot_ && (N & 127) == 0 && (G_ZV & 127) == 0 && (G_QOUT & 127) == 0 && (NFF & 127) == 0 && flag_on("Q4S_ROT_ACT");
    }
    if (had_on_) b.mixr = F32(MT * N);
    if (pc_pf_i8()) {
        // the widest activation row and the most weight rows of a dense prompt GEMM that PF_I8 takes (pc_chunk's gemm: Flash-Next 6144 and 12288)
        const size_t i8k = (size_t) std::max({(int) G_ZV, (int) G_QOUT, (int) N}), i8n = (size_t) std::max((int) G_QFULL, (int) G_CONV);
        b.i8a = A(MT * i8k + 8192); b.i8w = A(std::max(i8n * N, (size_t) N * i8k) + 8192); b.i8sa = F32(MT + 256); b.i8as = F32(MT + 256);
        b.i8sw = F32(i8n + 256); b.i8ws = F32(i8n + 256);
    }
    // a GDN layer's scratch
    // (upstream's fused input projections - [qkv | z | alpha | beta] rows of G_GDNF floats from one GEMM - are fp16 only: with
    // PF_I8 the qkv and z GEMMs stay apart, in 8 bits, as measured)
    b.fused = gdn_fused_inputs(cx_->device_name()) && !pc_pf_i8();
    if (b.fused) {
        S32(b.yf, GDN, MT * G_GDNF);
        S32(b.qkv, GDN, 1); S32(b.z, GDN, 1); S32(b.al, GDN, 1); S32(b.be, GDN, 1);
    } else {
        S32(b.qkv, GDN, MT * G_CONV); S32(b.z, GDN, MT * G_ZV); S32(b.al, GDN, MT * G_HV); S32(b.be, GDN, MT * G_HV);
    }
    S32(b.yg, GDN, MT * G_ZV); S16(b.ygh, GDN, MT * G_ZV); if (!b.gwy) { S32(b.gqn, GDN, MT * G_HK * G_SS); S32(b.gkn, GDN, MT * G_HK * G_SS); }
    if (b.gwy) {   // Q4M_GDN_WY: q/k padded to 32-row chunks, the padding kept zero - so memory of their own, not the shared scratch
        const size_t MT32 = ((MT + 31) / 32) * 32, ncm = (MT + 31) / 32;
        b.gqn = F32(MT32 * G_HK * G_SS); b.gkn = F32(MT32 * G_HK * G_SS);
        if (b.gqn.ptr) std::memset(b.gqn.ptr, 0, MT32 * G_HK * G_SS * 4);
        if (b.gkn.ptr) std::memset(b.gkn.ptr, 0, MT32 * G_HK * G_SS * 4);
        b.gwy_U = F32((size_t) G_HV * ncm * 32 * G_SS);
        b.gwy_W = F32((size_t) G_HV * ncm * 32 * G_SS);
        b.gwy_lg = F32((size_t) G_HV * ncm * 32);
        b.gwy_M = F32((size_t) G_HV * ncm * 32 * 32);
    }
    S32(b.gvc, GDN, MT * G_ZV); S32(b.ggb, GDN, MT * G_HV * 2); S32(b.gkq, GDN, MT * G_HK); S32(b.go, GDN, MT * G_ZV);
    if (b.fused) {
        S16(b.Wcat, GDN, (size_t) G_GDNF * N);
        S16(b.Wqkv, GDN, 1); S16(b.Wz, GDN, 1); S16(b.Wal, GDN, 1); S16(b.Wbe, GDN, 1);
    } else {
        S16(b.Wqkv, GDN, (size_t) G_CONV * N); S16(b.Wz, GDN, (size_t) G_ZV * N); S16(b.Wal, GDN, (size_t) G_HV * N);
        S16(b.Wbe, GDN, (size_t) G_HV * N);
    }
    // a QSA layer's
    S32(b.qfull, QSA, MT * G_QFULL); S32(b.kcur, QSA, MT * G_KV); S32(b.vcur, QSA, MT * G_KV); S32(b.iqr, QSA, MT * G_IQR);
    S32(b.ikr, QSA, MT * G_ID);
    const size_t QR = pc_qsa_rows() > 0 ? std::min(MT, (size_t) pc_qsa_rows()) : MT;   // Q1: the rows QSA's scratch holds
    S32(b.qcur, QSA, MT * G_QOUT); S16(b.qcurh, QSA, MT * G_QOUT); S32(b.qidx, QSA, MT * G_IH * G_ID); S32(b.scores, QSA, QR * MB);
    S(b.qids, QSA, 4 * MT * PC_QB); S32(b.part, QSA, pc_qsa_1p() && b.k4 ? 16 : QR * PC_QCHUNKS * G_QH * (G_QD + 2));
    S32(b.XQ, QSA, pc_qsa_rows() > 0 && pc_qsa_merge_h() ? 16 : 4 * MT * G_QOUT + MT * G_QOUT / 16);
    S16(b.xqh, QSA, MT * G_QOUT);
    S16(b.Wq, QSA, (size_t) G_QFULL * N); S16(b.Wk, QSA, (size_t) G_KV * N); S16(b.Wv, QSA, (size_t) G_KV * N);
    S16(b.Wiq, QSA, (size_t) G_IQR * N); S16(b.Wik, QSA, (size_t) G_ID * N);
    // the routed experts' (and the shared expert's)
    S32(b.logits, MOE, MT * nexp_); S(b.ids, MOE, 4 * MT * TOPK); S32(b.wts, MOE, MT * TOPK);
    S(b.bcnt, MOE, 4 * (size_t) nblk_max * nexp_); S(b.boff, MOE, 4 * (size_t) nblk_max * nexp_);
    S(b.eoff, MOE, 4 * nexp_); S(b.tiles, MOE, 8 * (size_t) (b.maxrows / b.tm + 1));
    if (b.gu6) { S(b.groups, MOE, 16 * (size_t) (b.maxrows / b.tm + 1)); S(b.dgroups, MOE, 16 * (size_t) (b.maxrows / b.tm + 1)); }
    S(b.stok, MOE, 4 * (size_t) b.maxrows); S32(b.sw, MOE, b.maxrows); S(b.pos, MOE, 4 * MT * TOPK);
    // (upstream 12-08: the .strata matrix-unit experts' hi/lo activations double XS and HS, and their gate/up rows need GU)
    S16(b.XS, MOE, (size_t) b.maxrows * N * (b.sxhl ? 2 : 1)); S16(b.HS, MOE, (size_t) b.maxrows * NFF * (b.sxhl ? 2 : 1));
    S32(b.YE, MOE, (size_t) b.maxrows * N);
    if (b.sxmm || b.sxsg) S32(b.GU, MOE, (size_t) b.maxrows * NFF);
    S32(b.yr, MOE, MT * N); S32(b.gsh, MOE, MT * NFF); S32(b.ush, MOE, MT * NFF); S16(b.hh, MOE, MT * NFF); S32(b.ys, MOE, MT * N);
    S32(b.sgv, MOE, MT);
    S16(b.Wr, MOE, (size_t) nexp_ * N); S16(b.Wsg, MOE, (size_t) N); S16(b.Wshg, MOE, (size_t) NFF * N);
    S16(b.Wshu, MOE, (size_t) NFF * N); S16(b.Wshd, MOE, (size_t) N * NFF);
    // layer 0's PLE block's rows and projections
    S16(b.pembh, PLE, MT * N); S32(b.pkey, PLE, MT * G_HCD); S32(b.pval, PLE, MT * N); S32(b.keyn, PLE, MT * G_HCD);
    S32(b.qn, PLE, MT * G_HCD); S32(b.gated, PLE, MT * G_HCD);
    S16(b.Wpk, PLE, (size_t) G_HCD * N); S16(b.Wpv, PLE, (size_t) N * N);
    if (al) {   // each phase from the arena's start, its buffers page-aligned
        constexpr size_t PG = 16384;
        size_t end[NPH] = {}, top = 0;
        std::vector<size_t> at(pend.size());
        for (size_t i = 0; i < pend.size(); ++i) {
            const auto& [d, ph, n] = pend[i];
            at[i] = end[ph];
            end[ph] += (n + PG - 1) / PG * PG;
            top = std::max(top, end[ph]);
        }
        b.arena = A(top);
        if (!pc_count_) {
            for (size_t i = 0; i < pend.size(); ++i) *std::get<0>(pend[i]) = mtl::view(b.arena, at[i], std::get<2>(pend[i]));
            if (first)
                std::fprintf(stderr, "strata metal: STRATA_METAL_PROMPT_ALIAS=1: the scratch of a GDN layer, a QSA layer, the experts "
                                     "and the PLE block share %.2f GB at %zu-row pieces (%.2f + %.2f + %.2f + %.2f GB apart)\n",
                             top / 1e9, MT, end[GDN] / 1e9, end[QSA] / 1e9, end[MOE] / 1e9, end[PLE] / 1e9);
        }
    }
    if (pc_qsa_kvh() && b.k4 && b.kvh_k.ptr == nullptr) {   // R9: made here so init_slots' memory rule counts them
        // (kept across setups, see above: not among the chunk's own scratch that the next setup frees)
        b.kvh_k = K((size_t) max_cells_ * G_QKV * G_QD * 2);
        b.kvh_v = K((size_t) max_cells_ * G_QKV * G_QD * 2);
        if (!pc_count_)
            std::fprintf(stderr, "strata metal: STRATA_METAL_QSA_KVH=1: a QSA layer's K/V decoded to fp16 once a prompt piece "
                                 "(2 x %.0f MB at %lld cells)\n", b.kvh_k.bytes / 1048576.0, (long long) max_cells_);
    } else if (pc_qsa_kvh() && !b.k4 && first) {
        std::fprintf(stderr, "strata metal: STRATA_METAL_QSA_KVH=1 needs the M5's matrix-unit layout (COOP_K4): off\n");
    }
    if (pc_qsa_merge_h() && first)
        std::fprintf(stderr, "strata metal: STRATA_METAL_QSA_MERGE_H=1: the prompt path's QSA merge writes fp16 directly\n");
    if (pc_qsa_rows() > 0 && first)
        std::fprintf(stderr, "strata metal: STRATA_METAL_QSA_ROWS=%d: a QSA layer's scores, picks, attention and merge run %d "
                             "rows at a time (partials %.0f MB + scores %.0f MB at %zu-row pieces, not %.0f + %.0f)\n",
                     pc_qsa_rows(), pc_qsa_rows(), b.part.bytes / 1048576.0, b.scores.bytes / 1048576.0, MT,
                     MT * PC_QCHUNKS * G_QH * (G_QD + 2) * 4 / 1048576.0, MT * (double) MB * 4 / 1048576.0);
    if (pc_hc_bf16() && first)
        std::fprintf(stderr, "strata metal: STRATA_METAL_HC_BF16=1: the prompt residual kept as bf16 from layer 1 to the final "
                             "norm (%.0f MB)\n", b.Rb.bytes / 1048576.0);
    if (pc_qsa_1p() && first)
        std::fprintf(stderr, "strata metal: STRATA_METAL_QSA_1P=1: %s\n",
                     b.k4 ? "a QSA layer's attention in one pass (qsa_attn_1p), no partials and no merge"
                          : "needs the M5's matrix-unit layout (COOP_K4): off");
    if (pc_count_) {   // W2's count: the PLE rows the first setup makes below (the helper reader's when it would open)
        *pc_count_ += (pc_ple_first() && ple_on_ ? 4 * MT * N : 0) + (ple_ahead_mode() > 0 && ple_on_ ? 4 * MT * N : 0);
        return true;
    }
    if (pc_ple_first() && first && ple_on_) {   // R1b: the helper's reader opened once, here (init_slots' memory reading counts it)
        std::string e;
        const bool direct = ss_ && ss_->ple.table && ss_->ple.table->mode() == strata::kernels::PleIo::Direct;
        const bool ok = direct && !g_ple_first_path.empty() && ple_first_.open(g_ple_first_path, e);
        std::fprintf(stderr, "strata metal: STRATA_METAL_PLE_FIRST=1: %s%s%s\n",
                     ok ? "a read's first piece's PLE rows are read on a helper reader while the slots decode" : "off",
                     !direct ? " (the table is not read with Direct I/O)" : g_ple_first_path.empty() ? " (no table path)" : "",
                     e.empty() ? "" : (" (" + e + ")").c_str());
    }
    if (ple_first_.on()) {   // R1b: its rows (made here so init_slots' memory rule counts them)
        ple_first_.drop();
        if (ple_first_buf_.ptr) cx_->free(ple_first_buf_);
        ple_first_buf_ = K(4 * MT * N);   // (swapped with b.pemb: neither is among b.owned)
    }
    if (ple_ahead_mode() > 0 && ple_on_) {   // R1: the rows read ahead (made here so init_slots' memory rule counts them)
        ple_ahead_.drop();
        if (ple_ahead_buf_.ptr) cx_->free(ple_ahead_buf_);
        ple_ahead_buf_ = K(4 * MT * N);
    }
    // (the expert GEMM tiles b.gu3 / b.dn3 are decided above, before the plan's buffers are sized)
    // b.meta's gate/up and down grids are mm_scan's to write, one layer's worth per layer, from the plan (pc_chunk):
    // the v2 tile is the layer's quant type's, so one grid for the whole chunk cannot be right (src/moe_tiles.h)
    if (b.gu6) {   // G1: mm_gu6's and mm_down6's column blocks (their group counts come from mm_group)
        b.meta.as<uint32_t>()[11] = NFF / 32;
        b.meta.as<uint32_t>()[14] = pc_gu6().dsg ? N / pc_gu6().dtn : 0;
    }
    std::fprintf(stderr, "strata metal: prompt kernels (mac-kern's prompt chain) for chunks of %d rows, %s, ready in %.0f ms\n",
                 C, b.k4 ? "matrix-unit register operands (COOP_K4)" : "the older expert / attention kernels (no M5 layout)",
                 now_ms() - t0);
    return true;
}

// STRATA_PROMPT_KPROF: the per-dispatch GPU times of one chunk (see pc_chunk).  The table (all profiled chunks summed) is
// rewritten after every chunk to the file named by the variable's value (stderr if it is not a path): the engine may leave
// without running atexit handlers.
void Window::pc_kprof(const std::vector<mtl::Dispatch>& ds, int nT, int64_t pos0) {
    static std::map<std::string, std::pair<double, int>> acc;
    double sum = 0;
    for (const auto& d : ds) {
        std::string k = d.p->name;
        if (k.rfind("gemm_f16", 0) == 0 || k.rfind("gemm_hc_up", 0) == 0) {
            for (const auto& a : d.args)
                if (a.bytes.size() == sizeof(PcGemmArgs)) {
                    PcGemmArgs g;
                    std::memcpy(&g, a.bytes.data(), sizeof g);
                    k += " M" + std::to_string(g.M) + " N" + std::to_string(g.N) + " K" + std::to_string(g.K);
                    break;
                }
        } else if (k.rfind("dq_f16", 0) == 0) {
            for (const auto& a : d.args)
                if (a.bytes.size() == sizeof(PcDqArgs)) {
                    PcDqArgs g;
                    std::memcpy(&g, a.bytes.data(), sizeof g);
                    k += " in" + std::to_string(g.n_in) + " out" + std::to_string(g.n_out);
                    break;
                }
        }
        const double s = cx_->run({d}, 1, false, false);
        sum += s;
        auto& e = acc[k];
        e.first += s;
        e.second += 1;
    }
    const double g0 = now_ms();
    const double gg = cx_->run(ds);
    const char* path = std::getenv("STRATA_PROMPT_KPROF");
    FILE* f = path != nullptr && path[0] == '/' ? std::fopen(path, "w") : stderr;
    if (f == nullptr) f = stderr;
    double tot = 0;
    std::vector<std::pair<double, std::string>> v;
    for (auto& [k, x] : acc) { tot += x.first; v.emplace_back(x.first, k); }
    std::sort(v.begin(), v.end(), [](auto& a, auto& b) { return a.first > b.first; });
    std::fprintf(f, "KPROF-TABLE total %.1f ms over all profiled chunks\n", tot * 1e3);
    for (auto& [t, k] : v) std::fprintf(f, "KPROF %9.2f ms %5.1f%% n=%-5d %s\n", t * 1e3, 100 * t / tot, acc[k].second, k.c_str());
    std::fprintf(f, "KPROF chunk pos %lld rows %d: %zu dispatches, sum of single-dispatch GPU times %.1f ms; the same chunk as one command buffer %.1f ms (GPU %.1f)\n",
                 (long long) pos0, nT, ds.size(), sum * 1e3, now_ms() - g0, gg * 1e3);
    if (f != stderr) std::fclose(f);
}

// The host rows of a chunk: the token embedding rows (dequantized from the model file; rows of an image are the caller's) and the
// PLE table rows of its tokens.  Pure CPU work on the model file: it can run beside the GPU's previous chunk.
bool Window::pc_host_rows(const int64_t* tokens, int nT, int64_t pos0, const int32_t prev_in[2], PcHost& out) {
    const double t0 = now_ms();
    out.nT = nT;
    out.pos0 = pos0;
    out.ok = true;
    const gguf::Tensor& te = T("token_embd.weight");
    const size_t rb = ref::row_bytes(te.type, N);
    out.emb.resize((size_t) nT * N);
    for (int t = 0; t < nT; ++t)
        if (img_row(pos0 + t) == nullptr)
            ref::dequant(te.type, (const uint8_t*) W_.ptr + te.offset + (size_t) tokens[t] * rb, out.emb.data() + (size_t) t * N, N);
    out.ms_emb = now_ms() - t0;
    if (ple_on_) {
        strata::core::SessionState& ss = *ss_;
        std::vector<uint32_t> rows((size_t) nT * strata::kernels::PLE_N_HEADS);
        int32_t prev[2] = {prev_in[0], prev_in[1]};
        for (int t = 0; t < nT; ++t) {
            const int32_t tk = (int32_t) tokens[t];
            strata::kernels::ngram_rows(&tk, prev, 1, ss.ple.consts, rows.data() + (size_t) t * strata::kernels::PLE_N_HEADS);
            prev[0] = prev[1];
            prev[1] = tk;
        }
        out.ple.resize((size_t) nT * N);
        if (!ss.ple.table->gather_batch(rows.data(), (size_t) nT, out.ple.data(), out.err)) out.ok = false;
    }
    out.ms = now_ms() - t0;
    return out.ok;
}

// one chunk of nT rows at cells pos0.. (the window state is exactly at pos0 before, at pos0 + nT after).  next_tokens: the
// following chunk of the same prompt, whose host rows are computed on a thread while this chunk runs on the GPU.
bool Window::pc_chunk(const int64_t* tokens, int nT, int64_t pos0, std::string& err, const int64_t* next_tokens, int next_nT) {
    PromptBufs& b = pb_;
    strata::core::SessionState& ss = *ss_;
    const double th0 = now_ms();
    // ---- the rows: the embedding into every stream; the PLE table rows
    PcHost cur;
    bool have = false;
    if (pc_next_.valid()) {
        cur = pc_next_.get();
        have = cur.ok && cur.pos0 == pos0 && cur.nT == nT;
        if (have) b.hidden_ms += cur.ms;
    }
    if (have) { b.emb_ms += cur.ms_emb; b.ple_ms += cur.ms - cur.ms_emb; }
    // Upstream's host rows (pc_host_rows on a thread beside the last chunk's GPU work) are copied in when they are this chunk's;
    // otherwise the rows are made here, straight into the buffers, and R1 / R1b's PLE rows read ahead are taken when they match
    double th1 = th0;   // the embedding rows' end (STRATA_METAL_KPROF_PROMPT's host split)
    mrope_sync(pos0, nT);
    if (have) {
        for (int t = 0; t < nT; ++t) {
            float* r = b.R.as<float>() + (size_t) t * HC * N;
            if (const float* img = img_row(pos0 + t)) std::memcpy(r, img, (size_t) N * 4);
            else std::memcpy(r, cur.emb.data() + (size_t) t * N, (size_t) N * 4);
            for (int c = 1; c < HC; ++c) std::memcpy(r + (size_t) c * N, r, (size_t) N * 4);
        }
        th1 = now_ms();
        if (ple_on_) std::memcpy(b.pemb.as<float>(), cur.ple.data(), (size_t) nT * N * 4);
        if (ple_ahead_.ready()) {   // R1 read the same rows: not needed
            ++pa_.dropped;
            ple_ahead_.drop();
        }
        if (ple_first_.pos() == pos0) {   // R1b likewise
            pf_.join_ms += ple_first_.join();
            ++pf_.dropped;
            pf_.helper_ms += ple_first_.ahead().gather_ms();
            ple_first_.drop();
        }
    } else {
        const gguf::Tensor& te = T("token_embd.weight");
        const size_t rb = ref::row_bytes(te.type, N);
        for (int t = 0; t < nT; ++t) {
            float* r = b.R.as<float>() + (size_t) t * HC * N;
            if (const float* img = img_row(pos0 + t)) std::memcpy(r, img, (size_t) N * 4);
            else ref::dequant(te.type, (const uint8_t*) W_.ptr + te.offset + (size_t) tokens[t] * rb, r, N);
            for (int c = 1; c < HC; ++c) std::memcpy(r + (size_t) c * N, r, (size_t) N * 4);
        }
        th1 = now_ms();
        b.emb_ms += th1 - th0;
        if (ple_on_) {
            std::vector<uint32_t> rows((size_t) nT * strata::kernels::PLE_N_HEADS);
            int32_t prev[2] = {ss.ple_prev[0], ss.ple_prev[1]};
            for (int t = 0; t < nT; ++t) {
                const int32_t tk = (int32_t) tokens[t];
                strata::kernels::ngram_rows(&tk, prev, 1, ss.ple.consts, rows.data() + (size_t) t * strata::kernels::PLE_N_HEADS);
                prev[0] = prev[1];
                prev[1] = tk;
            }
            bool got = false;
            if (ple_ahead_.ready()) {   // R1: rows read ahead while the last piece ran, used only for exactly these row ids
                if (ple_ahead_.matches(rows.data(), nT)) {
                    if (ple_ahead_mode() == 2) {   // check: the normal read too, byte for byte
                        if (!ss.ple.table->gather_batch(rows.data(), (size_t) nT, b.pemb.as<float>(), err)) return false;
                        const size_t nb = (size_t) nT * N * sizeof(float);
                        const uint8_t *x = b.pemb.as<uint8_t>(), *y = ple_ahead_buf_.as<uint8_t>();
                        int64_t bad = 0, first = -1;
                        if (std::memcmp(x, y, nb) != 0)
                            for (size_t i = 0; i < nb; ++i)
                                if (x[i] != y[i]) { if (first < 0) first = (int64_t) i; ++bad; }
                        ++pa_.checked;
                        pa_.bad += bad;
                        if (bad > 0) {
                            std::fprintf(stderr, "strata metal: PLE AHEAD CHECK FAILED: %lld of %zu bytes differ in the rows of %d "
                                                 "tokens at cell %lld (first at byte %lld: token %lld)\n", (long long) bad, nb, nT,
                                         (long long) pos0, (long long) first, (long long) (first / (int64_t) (N * sizeof(float))));
                            err = "metal prompt: STRATA_METAL_PLE_AHEAD=check: the rows read ahead differ from the rows read now";
                            ple_ahead_.drop();
                            return false;
                        }
                    } else {
                        std::swap(b.pemb, ple_ahead_buf_);   // the dispatches below bind b.pemb by address
                    }
                    ++pa_.used;
                    got = true;
                } else {
                    ++pa_.dropped;
                }
                ple_ahead_.drop();
            }
            if (!got && ple_first_.pos() == pos0) {   // R1b: the first piece's rows, read while the slots decoded
                pf_.join_ms += ple_first_.join();
                if (ple_first_.ahead().matches(rows.data(), nT)) {   // exactly these row ids (else read the normal way)
                    std::swap(b.pemb, ple_first_buf_);   // the dispatches below bind b.pemb by address
                    ++pf_.used;
                    got = true;
                } else {
                    ++pf_.dropped;
                }
                pf_.helper_ms += ple_first_.ahead().gather_ms();
                ple_first_.drop();
            }
            if (!got && !ss.ple.table->gather_batch(rows.data(), (size_t) nT, b.pemb.as<float>(), err)) return false;
        }
        b.ple_ms += now_ms() - th1;
    }
    b.host_ms += now_ms() - th0;
    const double th2 = now_ms();
    std::vector<mtl::Dispatch> ds;
    ds.reserve(2400);
    nb_ = false;
    if (pend_fold_ > 0) {   // the last window's commit, first
        fold(ds, pend_fold_, 1 - hp_);
        pend_fold_ = 0;
    }
    auto P_ = [&](int l, const std::string& fn, const mtl::Constants& c = {}, const std::string& key = "") {
        return P(l, fn, c, "pc:" + (key.empty() ? fn : key));
    };
    auto D = [&](const mtl::Pipeline* p, std::vector<mtl::Arg> a, uint32_t gx, uint32_t gy, uint32_t tg, uint32_t gz = 1) {
        mtl::Dispatch d;
        d.p = p;
        d.args = std::move(a);
        d.grid[0] = gx; d.grid[1] = gy; d.grid[2] = gz;
        d.tg[0] = tg;
        mtl::require_fit(d, "prompt-chain dispatch");
        ds.push_back(std::move(d));
    };
    auto gemm = [&](const mtl::Buffer& A, const mtl::Buffer& B, const mtl::Buffer& Y, int M, int Nn, int K) {
        // PF_I8: the big dense GEMMs in 8 bits (the bounds are the scratch's, pc_setup: Flash-Next K <= 6144, Nn <= 12288)
        if (pc_pf_i8() && (size_t) Nn * K >= (size_t) N * N && K <= std::max({(int) G_ZV, (int) G_QOUT, (int) N}) &&
            Nn <= std::max((int) G_QFULL, (int) G_CONV)) {
            PcGemmArgs g{M, Nn, K, 0};
            struct { uint32_t K, rows; } qa{(uint32_t) K, (uint32_t) M}, qw{(uint32_t) K, (uint32_t) Nn};
            D(P_(b.lib, "i8q"), {mtl::Arg::B(A), mtl::Arg::B(b.i8a), mtl::Arg::B(b.i8sa), mtl::Arg::B(b.i8as), mtl::Arg::V(qa)}, M, 1, 256);
            D(P_(b.lib, "i8q"), {mtl::Arg::B(B), mtl::Arg::B(b.i8w), mtl::Arg::B(b.i8sw), mtl::Arg::B(b.i8ws), mtl::Arg::V(qw)}, Nn, 1, 256);
            const int tm = Nn >= 10240 ? 128 : 64, tn = Nn >= 10240 ? 64 : 128;
            D(P_(b.lib, "gemm_i8_" + std::to_string(tm) + "_" + std::to_string(tn) + "_4"),
              {mtl::Arg::B(b.i8a), mtl::Arg::B(b.i8w), mtl::Arg::B(Y), mtl::Arg::V(g), mtl::Arg::B(b.i8sa), mtl::Arg::B(b.i8as),
               mtl::Arg::B(b.i8sw), mtl::Arg::B(b.i8ws)}, (Nn + tn - 1) / tn, (M + tm - 1) / tm, 128);
            return;
        }
        int tm = 64, tn = Nn <= 64 ? 32 : 64;
        gemm_tile(cx_->device_name(), Nn, K, tm, tn);
        const std::string fn = "gemm_f16_" + std::to_string(tm) + "_" + std::to_string(tn) + "_4";
        PcGemmArgs g{M, Nn, K, 0};
        D(P_(b.lib, fn), {mtl::Arg::B(A), mtl::Arg::B(B), mtl::Arg::B(Y), mtl::Arg::V(g)}, (Nn + tn - 1) / tn, (M + tm - 1) / tm, 128);
    };
    auto dq = [&](const gguf::Tensor& t, const mtl::Buffer& out, size_t out_off = 0, uint32_t perm = 0) {
        const int n_in = (int) t.shape[0], n_out = t.shape.size() > 1 ? (int) t.shape[1] : 1;
        PcDqArgs a{(uint32_t) n_in, (uint32_t) n_out, (uint32_t) ref::row_bytes(t.type, n_in), perm};
        D(P_(b.lib, "dq_f16_" + std::to_string(t.type)), {mtl::Arg::B(W_, t.offset), mtl::Arg::B(out, out_off), mtl::Arg::V(a)},
          (n_in / pc_unit_of(t.type) + 63) / 64, n_out, 64);
        if (rot_ && !b.rot_act && pc_rotated(t.name)) {   // stored in the rotated domain (W H128 on K): the chunk's fp16 weights are de-rotated here, the activations stay as they are
            const uint32_t nk = (uint32_t) n_in;
            D(P_(lsx_, "q4m_unrot_f16"), {mtl::Arg::B(out, out_off), mtl::Arg::V(nk)}, (uint32_t) ((n_in / 128 + 3) / 4), (uint32_t) n_out, 128);
        }
    };
    auto rot16 = [&](const mtl::Buffer& xh, int n_cols) {
        if (!b.rot_act) return;
        const uint32_t nk = (uint32_t) n_cols;
        D(P_(lsx_, "q4m_unrot_f16"), {mtl::Arg::B(xh), mtl::Arg::V(nk)}, (uint32_t) ((n_cols / 128 + 3) / 4), (uint32_t) nT, 128);
    };
    auto act16 = [&](const mtl::Buffer& x, const mtl::Buffer& xh, size_t n) {
        const uint32_t nn = (uint32_t) n;
        D(P_(b.lib, "act_f16"), {mtl::Arg::B(x), mtl::Arg::B(xh), mtl::Arg::V(nn)}, (nn + 255) / 256, 1, 256);
    };
    int cur_inj = 0;
    bool rbf = false;   // N1: R lives in b.Rb (bf16) from here
    auto hc_read = [&](const std::string& pre, bool apply) {
        const gguf::Tensor &tn = T(pre + "_norm.weight"), &tdn = T(pre + "_down.weight"), &tin = T(pre + "_inject.weight"),
                           &tup = T(pre + "_up.weight");
        dq(tdn, b.WD);
        dq(tin, b.WD, (size_t) 2 * LR * HC * N);
        GrArgs a{N, HC, LR, (uint32_t) nT, apply ? 1u : 0u, eps_};
        PcEpiArgs ea{(uint32_t) nT, N, HC, LR};
        dq(tup, b.WU, 0, HC);
        D(P_(b.lib, rbf ? "gr_norm_hb" : "gr_norm_h"), {mtl::Arg::B(rbf ? b.Rb : b.R), mtl::Arg::B(b.bo), mtl::Arg::B(b.inj[cur_inj]), mtl::Arg::B(W_, tn.offset),
                                  mtl::Arg::B(b.xnh), mtl::Arg::V(a)}, HC, nT, 256);
        gemm(b.xnh, b.WD, b.V, nT, LR + HC, HC * N);
        D(P_(b.lib, "gr_epi_down"), {mtl::Arg::B(b.V), mtl::Arg::B(b.loh), mtl::Arg::B(b.inj[1 - cur_inj]), mtl::Arg::V(ea)},
          (nT * (LR + HC) + 255) / 256, 1, 256);
        PcGemmArgs g{nT, HC * N, LR, 0};
        D(P_(b.lib, "gemm_hc_up_64_64_4"), {mtl::Arg::B(b.loh), mtl::Arg::B(b.WU), mtl::Arg::B(b.xnh), mtl::Arg::B(b.mixed),
                                           mtl::Arg::B(b.mixh), mtl::Arg::V(g), mtl::Arg::V(ea)},
          HC * N / 64, (nT + 63) / 64, 128);
        rot16(b.mixh, N);
        cur_inj = 1 - cur_inj;
    };
    const int hp = hp_;
    int gi = 0, qi = 0;
    for (int l = 0; l < G_NL; ++l) {
        const std::string bl = "blk." + std::to_string(l) + ".";
        if (l == 1 && pc_hc_bf16()) {   // N1: layer 0 and its PLE block ran on fp32 R; bf16 from here
            const uint32_t nr = (uint32_t) nT * HC * N;
            D(P_(b.lib, "r_bf16"), {mtl::Arg::B(b.R), mtl::Arg::B(b.Rb), mtl::Arg::V(nr)}, (nr + 255) / 256, 1, 256);
            rbf = true;
        }
        hc_read(bl + "hc_attn", l > 0 && !(l == 1 && ple_on_));
        if (taps_on_ && tap_block_input_ && tap_slot_[l] >= 0) tap_block_dispatch(ds, l, b.mixed, N, tap_pro_buf(b.C + MAXT), nT);   // DFlash2 block-input
        if (l % G_QI != G_QI - 1) {
            dq(T(bl + "ssm_out.weight"), b.Wout);
            PcGdnPArgs ga{(uint32_t) nT, G_HK, G_HV, G_CONV, eps_, 0};
            if (b.fused) {
                dq(T(bl + "attn_qkv.weight"), b.Wcat, 0);
                dq(T(bl + "attn_gate.weight"), b.Wcat, (size_t) 2 * G_CONV * N);
                dq(T(bl + "ssm_alpha.weight"), b.Wcat, (size_t) 2 * (G_CONV + G_ZV) * N);
                dq(T(bl + "ssm_beta.weight"), b.Wcat, (size_t) 2 * (G_CONV + G_ZV + G_HV) * N);
                gemm(b.mixh, b.Wcat, b.yf, nT, G_GDNF, N);
                D(P_(b.lgdn, "gdn_pre", mtl::Constants().i(7, G_GDNF), "gdn_pre_f"),
                  {mtl::Arg::B(b.yf), mtl::Arg::B(ghist_[hp][(size_t) gi]), mtl::Arg::B(W_, T(bl + "ssm_conv1d.weight").offset),
                   mtl::Arg::B(b.yf, (size_t) 4 * (G_CONV + G_ZV)), mtl::Arg::B(b.yf, (size_t) 4 * (G_CONV + G_ZV + G_HV)),
                   mtl::Arg::B(W_, T(bl + "ssm_dt.bias").offset), mtl::Arg::B(W_, T(bl + "ssm_a").offset), mtl::Arg::B(b.gqn),
                   mtl::Arg::B(b.gkn), mtl::Arg::B(b.gvc), mtl::Arg::B(b.ggb), mtl::Arg::B(b.gkq),
                   mtl::Arg::B(ghist_[1 - hp][(size_t) gi]), mtl::Arg::V(ga)},
                  G_HK + G_HV / 2, nT, 256);
            } else {
                dq(T(bl + "attn_qkv.weight"), b.Wqkv);
                dq(T(bl + "attn_gate.weight"), b.Wz);
                dq(T(bl + "ssm_alpha.weight"), b.Wal);
                dq(T(bl + "ssm_beta.weight"), b.Wbe);
                gemm(b.mixh, b.Wqkv, b.qkv, nT, G_CONV, N);
                gemm(b.mixh, b.Wz, b.z, nT, G_ZV, N);
                gemm(b.mixh, b.Wal, b.al, nT, G_HV, N);
                gemm(b.mixh, b.Wbe, b.be, nT, G_HV, N);
                D(P_(b.lgdn, "gdn_pre"),
                  {mtl::Arg::B(b.qkv), mtl::Arg::B(ghist_[hp][(size_t) gi]), mtl::Arg::B(W_, T(bl + "ssm_conv1d.weight").offset),
                   mtl::Arg::B(b.al), mtl::Arg::B(b.be), mtl::Arg::B(W_, T(bl + "ssm_dt.bias").offset),
                   mtl::Arg::B(W_, T(bl + "ssm_a").offset), mtl::Arg::B(b.gqn), mtl::Arg::B(b.gkn), mtl::Arg::B(b.gvc),
                   mtl::Arg::B(b.ggb), mtl::Arg::B(b.gkq), mtl::Arg::B(ghist_[1 - hp][(size_t) gi]), mtl::Arg::V(ga)},
                  G_HK + G_HV / 2, nT, 256);
            }
            if (b.gwy && nT >= 32) {
                const uint32_t nc = (uint32_t) ((nT + 31) / 32);
                D(P_(b.lgdn, "gdn_cprep2", mtl::Constants().i(6, 0)),
                  {mtl::Arg::B(b.gqn), mtl::Arg::B(b.gkn), mtl::Arg::B(b.gvc), mtl::Arg::B(b.ggb),
                   mtl::Arg::B(b.gwy_U), mtl::Arg::B(b.gwy_W), mtl::Arg::B(b.gwy_lg), mtl::Arg::B(b.gwy_M), mtl::Arg::V(ga)},
                  G_HV, nc, 256);
                D(P_(b.lgdn, "gdn_cstate2", mtl::Constants().i(6, 0)),
                  {mtl::Arg::B(gst_[(size_t) gi]), mtl::Arg::B(b.gqn), mtl::Arg::B(b.gkn),
                   mtl::Arg::B(b.gwy_U), mtl::Arg::B(b.gwy_W), mtl::Arg::B(b.gwy_lg), mtl::Arg::B(b.gwy_M),
                   mtl::Arg::B(b.go), mtl::Arg::V(ga)},
                  G_HV * 4, 1, 128);
            } else {
                D(P_(b.lgdn, gdn_scan_name(cx_->device_name(), nT), mtl::Constants().i(6, 0)),
                  {mtl::Arg::B(gst_[(size_t) gi]), mtl::Arg::B(b.gqn), mtl::Arg::B(b.gkn), mtl::Arg::B(b.gvc), mtl::Arg::B(b.ggb),
                   mtl::Arg::B(b.gkq), mtl::Arg::B(b.go), mtl::Arg::V(ga)},
                  G_HV * 4, 1, 32 * 4);
            }
            if (b.fused)
                D(P_(b.lgdn, "gdn_post", mtl::Constants().i(7, G_GDNF), "gdn_post_f"),
                  {mtl::Arg::B(b.go), mtl::Arg::B(b.yf, (size_t) 4 * G_CONV), mtl::Arg::B(W_, T(bl + "ssm_norm.weight").offset),
                   mtl::Arg::B(b.ygh), mtl::Arg::B(b.yg), mtl::Arg::V(ga)},
                  G_HV, nT, 128);
            else
                D(P_(b.lgdn, "gdn_post"), {mtl::Arg::B(b.go), mtl::Arg::B(b.z), mtl::Arg::B(W_, T(bl + "ssm_norm.weight").offset),
                                          mtl::Arg::B(b.ygh), mtl::Arg::B(b.yg), mtl::Arg::V(ga)},
                  G_HV, nT, 128);
            rot16(b.ygh, G_ZV);
            gemm(b.ygh, b.Wout, b.bo, nT, N, G_ZV);
            ++gi;
        } else {
            dq(T(bl + "attn_q.weight"), b.Wq);
            dq(T(bl + "attn_k.weight"), b.Wk);
            dq(T(bl + "attn_v.weight"), b.Wv);
            dq(T(bl + "indexer.q_proj.weight"), b.Wiq);
            dq(T(bl + "indexer.k_proj.weight"), b.Wik);
            dq(T(bl + "attn_output.weight"), b.Wout);
            gemm(b.mixh, b.Wq, b.qfull, nT, G_QFULL, N);
            gemm(b.mixh, b.Wk, b.kcur, nT, G_KV, N);
            gemm(b.mixh, b.Wv, b.vcur, nT, G_KV, N);
            gemm(b.mixh, b.Wiq, b.iqr, nT, G_IQR, N);
            gemm(b.mixh, b.Wik, b.ikr, nT, G_ID, N);
            QsaArgs a{(uint32_t) pos0, 0, (uint32_t) max_cells_, (uint32_t) nT, eps_};
            D(P_(b.lqsa, "qsa_prep", qsa_c(), qsa_k()),
              {mtl::Arg::B(b.qfull), mtl::Arg::B(b.kcur), mtl::Arg::B(b.vcur), mtl::Arg::B(b.iqr), mtl::Arg::B(b.ikr),
               mtl::Arg::B(W_, T(bl + "attn_q_norm.weight").offset), mtl::Arg::B(W_, T(bl + "attn_k_norm.weight").offset),
               mtl::Arg::B(W_, T(bl + "indexer.q_norm.weight").offset), mtl::Arg::B(W_, T(bl + "indexer.k_norm.weight").offset),
               mtl::Arg::B(cs_), mtl::Arg::B(b.qcur), mtl::Arg::B(b.qidx), mtl::Arg::B(kq_[(size_t) qi]), mtl::Arg::B(vq_[(size_t) qi]),
               mtl::Arg::B(ksc_[(size_t) qi]), mtl::Arg::B(vsc_[(size_t) qi]), mtl::Arg::B(tail_[(size_t) qi]),
               mtl::Arg::B(dead_[(size_t) qi]), mtl::Arg::B(pooled_[(size_t) qi]), mtl::Arg::V(a), mtl::Arg::B(mrope_)},
              G_QPREP, nT, 256);
            // upstream's STRATA_PROMPT_MERGEH (default on, =0 off) and M1's STRATA_METAL_QSA_MERGE_H=1 are the same kernel, qsa_merge_h
            static const bool mergeh = [] { const char* e = std::getenv("STRATA_PROMPT_MERGEH"); return !(e && std::string(e) == "0"); }();
            // Q1: the rows in blocks of QR (one block, the whole piece, unless STRATA_METAL_QSA_ROWS is set); a block's rows
            // are the cells pos0 + r0 .. and its scores and partials sit at the scratch's start
            const int QR = pc_qsa_rows() > 0 ? pc_qsa_rows() : nT;
            for (int r0 = 0; r0 < nT; r0 += QR) {
            const int nr = std::min(QR, nT - r0);
            const QsaArgs as{(uint32_t) (pos0 + r0), 0, (uint32_t) max_cells_, (uint32_t) nr, eps_};
            const size_t o = (size_t) r0;
            if (pos0 + r0 + nr > PC_QB) {   // some row's context is past the budget: the indexer selects
                if (b.k4)
                    D(P_(b.lqsa, "qsa_score_mm"), {mtl::Arg::B(b.qidx, o * G_IH * G_ID * 4), mtl::Arg::B(pooled_[(size_t) qi]),
                                                 mtl::Arg::B(dead_[(size_t) qi]), mtl::Arg::B(b.scores), mtl::Arg::V(as)},
                      (uint32_t) (((pos0 + r0 + nr) / 4 + 1 + 63) / 64), (nr + 15) / 16, 128);
                else
                    D(P_(b.lqsa, "qsa_score"), {mtl::Arg::B(b.qidx, o * G_IH * G_ID * 4), mtl::Arg::B(pooled_[(size_t) qi]),
                                              mtl::Arg::B(dead_[(size_t) qi]), mtl::Arg::B(b.scores), mtl::Arg::V(as)},
                      (uint32_t) (((pos0 + r0 + nr) / 4 + 1 + 7) / 8), nr, 256);
            }
            D(P_(b.lqsa, "qsa_topk"), {mtl::Arg::B(b.scores), mtl::Arg::B(b.qids, o * PC_QB * 4), mtl::Arg::V(as)}, nr, 1, 1024);
            if (b.k4) {
                // R9 (STRATA_METAL_QSA_KVH=1): the layer's K/V rows [0, pos0 + nT) - every cell a pick can name, this
                // piece's own included (qsa_prep wrote them) - decoded to fp16 once into the shared scratch, and
                // qsa_attn_mm reads the halves (function constant 9): the same operand bits, so the same partials
                const bool kvh = b.kvh_k.ptr != nullptr;
                if (r0 == 0) {   // the whole piece's K/V halves and fp16 queries, once
                    const uint32_t nq = (uint32_t) nT * G_QOUT;
                    if (kvh) {
                        const uint32_t nrow = (uint32_t) ((pos0 + nT) * G_QKV);
                        D(P_(b.lqsa, "qsa_kv_h"), {mtl::Arg::B(kq_[(size_t) qi]), mtl::Arg::B(vq_[(size_t) qi]), mtl::Arg::B(ksc_[(size_t) qi]),
                                                  mtl::Arg::B(vsc_[(size_t) qi]), mtl::Arg::B(b.kvh_k), mtl::Arg::B(b.kvh_v), mtl::Arg::V(nrow)},
                          (nrow * 64 + 255) / 256, 1, 256);
                    }
                    D(P_(b.lqsa, "qsa_q_f16"), {mtl::Arg::B(b.qcur), mtl::Arg::B(b.qcurh), mtl::Arg::V(nq)}, (nq + 255) / 256, 1, 256);
                }
                if (kvh && pc_qsa_1p())   // D2: the attention and the merge's finish in one pass, into attn_output's operand
                    D(P_(b.lqsa, "qsa_attn_1p", mtl::Constants().b(7, true), "qsa_attn_1p#k4"),
                      {mtl::Arg::B(b.qcurh, o * G_QOUT * 2), mtl::Arg::B(b.kvh_k), mtl::Arg::B(b.kvh_v),
                       mtl::Arg::B(b.qids, o * PC_QB * 4), mtl::Arg::B(b.qfull, o * G_QFULL * 4), mtl::Arg::B(b.xqh, o * G_QOUT * 2),
                       mtl::Arg::V(as)},
                      G_QKV, nr, 128);
                else if (kvh)
                    D(P_(b.lqsa, "qsa_attn_mm", mtl::Constants().b(7, true).b(9, true), "qsa_attn_mm#k4kvh"),
                      {mtl::Arg::B(b.qcurh, o * G_QOUT * 2), mtl::Arg::B(b.kvh_k), mtl::Arg::B(b.kvh_v), mtl::Arg::B(ksc_[(size_t) qi]),
                       mtl::Arg::B(vsc_[(size_t) qi]), mtl::Arg::B(b.qids, o * PC_QB * 4), mtl::Arg::B(b.part), mtl::Arg::V(as)},
                      PC_QCHUNKS, G_QKV, 32, nr);
                else
                    D(P_(b.lqsa, "qsa_attn_mm", mtl::Constants().b(7, true), "qsa_attn_mm#k4"),
                      {mtl::Arg::B(b.qcurh, o * G_QOUT * 2), mtl::Arg::B(kq_[(size_t) qi]), mtl::Arg::B(vq_[(size_t) qi]),
                       mtl::Arg::B(ksc_[(size_t) qi]), mtl::Arg::B(vsc_[(size_t) qi]), mtl::Arg::B(b.qids, o * PC_QB * 4),
                       mtl::Arg::B(b.part), mtl::Arg::V(as)},
                      PC_QCHUNKS, G_QKV, 32, nr);
            } else {
                D(P_(b.lqsa, "qsa_attn"), {mtl::Arg::B(b.qcur, o * G_QOUT * 4), mtl::Arg::B(kq_[(size_t) qi]), mtl::Arg::B(vq_[(size_t) qi]),
                                          mtl::Arg::B(ksc_[(size_t) qi]), mtl::Arg::B(vsc_[(size_t) qi]), mtl::Arg::B(b.qids, o * PC_QB * 4),
                                          mtl::Arg::B(b.part), mtl::Arg::V(as)},
                  PC_QCHUNKS, G_QKV, 256, nr);
            }
            if (b.k4 && b.kvh_k.ptr != nullptr && pc_qsa_1p()) {
                // D2: qsa_attn_1p wrote xqh
            } else if (pc_qsa_merge_h() || mergeh) {   // M1: the merge straight into attn_output's fp16 operand (= act_f16 of plane 0)
                D(P_(b.lqsa, "qsa_merge_h"), {mtl::Arg::B(b.part), mtl::Arg::B(b.qfull, o * G_QFULL * 4), mtl::Arg::B(b.xqh, o * G_QOUT * 2),
                                             mtl::Arg::V(as)}, G_QH, nr, 256);
            } else {   // one block only (Q1 needs M1): qsa_merge's planes are strided by the piece's rows
                D(P_(b.lqsa, "qsa_merge"), {mtl::Arg::B(b.part), mtl::Arg::B(b.qfull), mtl::Arg::B(b.XQ), mtl::Arg::V(a)}, G_QH, nT, 256);
                act16(b.XQ, b.xqh, (size_t) nT * G_QOUT);
            }
            }
            rot16(b.xqh, G_QOUT);
            gemm(b.xqh, b.Wout, b.bo, nT, N, G_QOUT);
            ++qi;
        }
        // ---- MoE
        hc_read(bl + "hc_ffn", true);
        const gguf::Tensor &eg = T(bl + "ffn_gate_exps.weight"), &eu = T(bl + "ffn_up_exps.weight"), &ed = T(bl + "ffn_down_exps.weight");
        dq(T(bl + "ffn_gate_inp.weight"), b.Wr);
        dq(T(bl + "ffn_gate_inp_shexp.weight"), b.Wsg);
        dq(T(bl + "ffn_gate_shexp.weight"), b.Wshg);
        dq(T(bl + "ffn_up_shexp.weight"), b.Wshu);
        dq(T(bl + "ffn_down_shexp.weight"), b.Wshd);
        gemm(b.mixh, b.Wr, b.logits, nT, nexp_, N);
        const uint32_t nt = (uint32_t) nT;
        D(P_(b.lib, "route_topk"), {mtl::Arg::B(b.logits), mtl::Arg::B(b.ids), mtl::Arg::B(b.wts), mtl::Arg::V(nt), mtl::Arg::V((uint32_t) nexp_)}, (nT + 7) / 8, 1, 256);
        if (sx_on_) {
            // Qwen4 .strata routed experts for the chunk: pair kernels (q4m_moe.metal) on the router's ids / weights, the weighted sum into yr;
            // the shared expert and moe_out below are the GGUF path's
            if (sxp_rows_ < b.C) {
                sxp_rows_ = b.C;
                sxp_xr_ = cx_->alloc(4 * (size_t) b.C * N);
                sxp_gu_ = cx_->alloc(4 * (size_t) b.C * TOPK * 2 * NFF);
                sxp_act_ = cx_->alloc(4 * (size_t) b.C * TOPK * NFF);
                sxp_ye_ = cx_->alloc(4 * (size_t) b.C * TOPK * N);
                sxp_g_ = cx_->alloc(4 * (776 + (size_t) b.C * TOPK));
            }
            struct SxArgs { int32_t layer_base, topk, n_embd, n_ff, n_tok, sxd; } sa{l * nexp_, TOPK, N, NFF, nT, 1};
            const uint32_t npair = (uint32_t) nT * TOPK;
            const int nn = N;
            D(P_(lsx_, "q4m_fwht128"), {mtl::Arg::B(b.mixed), mtl::Arg::B(sxp_xr_), mtl::Arg::V(nn)}, (uint32_t) ((N / 128 + 3) / 4), (uint32_t) nT, 128);
            if (b.sxmm) {
                // the matrix-unit chunk: moe_mm.metal's plan (ragged tiles of one expert), the FWHT'd rows gathered as fp16, S_K gate/up (q4m_mm_gu),
                // the S_xd division + FWHT-128 of the activation (q4m_mm_act), S_K down (q4m_mm_dn), then mm_combine's weighted sum into yr
                const int nent = nT * TOPK, nblk = (nent + 1023) / 1024;
                PcMmPlanArgs pa{(uint32_t) nent, TOPK, (uint32_t) nexp_, (uint32_t) b.ms, (uint32_t) nblk,
                                (uint32_t) moe_grid_x(NFF, b.gu3[1], b.gu3[3]), (uint32_t) moe_grid_x(N, b.dn3[1], b.dn3[3])};
                const uint32_t nclr = (uint32_t) b.maxrows;
                D(P_(b.lib, "mm_clear"), {mtl::Arg::B(b.stok), mtl::Arg::V(nclr)}, (b.maxrows + 255) / 256, 1, 256);
                D(P_(b.lib, "mm_hist"), {mtl::Arg::B(b.ids), mtl::Arg::B(b.bcnt), mtl::Arg::V(pa)}, nblk, 1, 1024);
                D(P_(b.lib, "mm_scan6"), {mtl::Arg::B(b.bcnt), mtl::Arg::B(b.boff), mtl::Arg::B(b.eoff), mtl::Arg::B(b.tiles), mtl::Arg::B(b.meta),
                                          mtl::Arg::V(pa)}, 1, 1, nexp_);
                D(P_(b.lib, "mm_place"), {mtl::Arg::B(b.ids), mtl::Arg::B(b.wts), mtl::Arg::B(b.boff), mtl::Arg::B(b.eoff), mtl::Arg::B(b.stok),
                                          mtl::Arg::B(b.sw), mtl::Arg::B(b.pos), mtl::Arg::V(pa)}, nblk, 1, 1024);
                struct QmArgs { int32_t layer_base, n_embd, n_ff, hl; } qa{l * nexp_, N, NFF, b.sxhl ? b.maxrows : 0};
                const uint32_t ne = N;
                {
                    mtl::Dispatch g;
                    g.p = P_(lmm_, "q4m_mm_gather");
                    g.args = {mtl::Arg::B(sxp_xr_), mtl::Arg::B(b.stok), mtl::Arg::B(b.XS), mtl::Arg::V(qa)};
                    g.tg[0] = 256;
                    g.indirect = &b.meta;
                    g.ind_off = 8 * 4;
                    ds.push_back(g);
                }
                auto tl4 = [](const char* what, const int* t, int ms) { return std::string(what) + std::to_string(ms) + "_" + std::to_string(t[1]) + "_" + std::to_string(t[2]) + "_" + std::to_string(t[3]); };
                {
                    mtl::Dispatch gu;
                    const std::string fn = tl4("q4m_mm_gu_", b.gu3, b.ms);
                    gu.p = P_(lmm_, fn);
                    gu.args = {mtl::Arg::B(sx4_), mtl::Arg::B(sxd_), mtl::Arg::B(b.XS), mtl::Arg::B(b.GU), mtl::Arg::B(b.tiles), mtl::Arg::V(qa)};
                    gu.tg[0] = 32 * b.gu3[3];
                    gu.indirect = &b.meta;
                    gu.ind_off = 2 * 4;
                    ds.push_back(gu);
                }
                {
                    mtl::Dispatch ac;
                    ac.p = P_(lmm_, "q4m_mm_act");
                    ac.args = {mtl::Arg::B(b.GU), mtl::Arg::B(b.HS), mtl::Arg::V(qa)};
                    ac.tg[0] = 32 * (NFF / 128);
                    ac.indirect = &b.meta;
                    ac.ind_off = 8 * 4;
                    ds.push_back(ac);
                }
                {
                    mtl::Dispatch dn;
                    const std::string fn = tl4("q4m_mm_dn_", b.dn3, b.ms);
                    dn.p = P_(lmm_, fn);
                    dn.args = {mtl::Arg::B(sx4_), mtl::Arg::B(sxd_), mtl::Arg::B(b.HS), mtl::Arg::B(b.YE), mtl::Arg::B(b.tiles), mtl::Arg::V(qa)};
                    dn.tg[0] = 32 * b.dn3[3];
                    dn.indirect = &b.meta;
                    dn.ind_off = 5 * 4;
                    ds.push_back(dn);
                }
                const uint32_t ca[4] = {(uint32_t) nT, N, TOPK, 0};
                D(P_(b.lib, "mm_combine"), {mtl::Arg::B(b.YE), mtl::Arg::B(b.pos), mtl::Arg::B(b.sw), mtl::Arg::B(b.yr), mtl::Arg::V(ca)}, (nT * N + 255) / 256, 1, 256);
            } else if (b.sxsg) {
                // M1-M4 simdgroup_half8x8 grouped expert GEMMs (TM = 16, TN = 32, 4 simdgroups = 128 threads)
                const int nent = nT * TOPK, nblk = (nent + 1023) / 1024;
                PcMmPlanArgs pa{(uint32_t) nent, TOPK, (uint32_t) nexp_, 16u, (uint32_t) nblk, (uint32_t) ((NFF + 31) / 32), (uint32_t) ((N + 31) / 32)};
                const uint32_t nclr = (uint32_t) b.maxrows;
                D(P_(b.lib, "mm_clear"), {mtl::Arg::B(b.stok), mtl::Arg::V(nclr)}, (b.maxrows + 255) / 256, 1, 256);
                D(P_(b.lib, "mm_hist"), {mtl::Arg::B(b.ids), mtl::Arg::B(b.bcnt), mtl::Arg::V(pa)}, nblk, 1, 1024);
                D(P_(b.lib, "mm_scan"), {mtl::Arg::B(b.bcnt), mtl::Arg::B(b.boff), mtl::Arg::B(b.eoff), mtl::Arg::B(b.tiles), mtl::Arg::B(b.meta), mtl::Arg::V(pa)}, 1, 1, nexp_);
                D(P_(b.lib, "mm_place"), {mtl::Arg::B(b.ids), mtl::Arg::B(b.wts), mtl::Arg::B(b.boff), mtl::Arg::B(b.eoff), mtl::Arg::B(b.stok), mtl::Arg::B(b.sw), mtl::Arg::B(b.pos), mtl::Arg::V(pa)}, nblk, 1, 1024);
                struct QmSgArgs { int32_t layer_base, n_embd, n_ff, hl; } qa{l * nexp_, N, NFF, b.sxhl ? b.maxrows : 0};
                {
                    mtl::Dispatch g;
                    g.p = P_(lsx_, "q4m_sg_gather");
                    g.args = {mtl::Arg::B(sxp_xr_), mtl::Arg::B(b.stok), mtl::Arg::B(b.XS), mtl::Arg::V(qa)};
                    g.tg[0] = 256; g.indirect = &b.meta; g.ind_off = 8 * 4;
                    ds.push_back(g);
                }
                {
                    mtl::Dispatch gu;
                    gu.p = P_(lsx_, "q4m_sg_gu");
                    gu.args = {mtl::Arg::B(sx4_), mtl::Arg::B(sxd_), mtl::Arg::B(b.XS), mtl::Arg::B(b.GU), mtl::Arg::B(b.tiles), mtl::Arg::V(qa)};
                    gu.tg[0] = 128; gu.indirect = &b.meta; gu.ind_off = 2 * 4;
                    ds.push_back(gu);
                }
                {
                    mtl::Dispatch ac;
                    ac.p = P_(lsx_, "q4m_sg_act");
                    ac.args = {mtl::Arg::B(b.GU), mtl::Arg::B(b.HS), mtl::Arg::V(qa)};
                    ac.tg[0] = 32 * (NFF / 128); ac.indirect = &b.meta; ac.ind_off = 8 * 4;
                    ds.push_back(ac);
                }
                {
                    mtl::Dispatch dn;
                    dn.p = P_(lsx_, "q4m_sg_dn");
                    dn.args = {mtl::Arg::B(sx4_), mtl::Arg::B(sxd_), mtl::Arg::B(b.HS), mtl::Arg::B(b.YE), mtl::Arg::B(b.tiles), mtl::Arg::V(qa)};
                    dn.tg[0] = 128; dn.indirect = &b.meta; dn.ind_off = 5 * 4;
                    ds.push_back(dn);
                }
                const uint32_t ca[4] = {(uint32_t) nT, N, TOPK, 0};
                D(P_(b.lib, "mm_combine"), {mtl::Arg::B(b.YE), mtl::Arg::B(b.pos), mtl::Arg::B(b.sw), mtl::Arg::B(b.yr), mtl::Arg::V(ca)}, (nT * N + 255) / 256, 1, 256);
            } else {
            // the pairs grouped by expert: counts, offsets, order; then each expert's weights are decoded once for 8 pairs at a time
            D(P_(lsx_, "q4m_g_clear"), {mtl::Arg::B(sxp_g_)}, 4, 1, 256);
            D(P_(lsx_, "q4m_g_hist"), {mtl::Arg::B(b.ids), mtl::Arg::B(sxp_g_), mtl::Arg::V(sa)}, (npair + 255) / 256, 1, 256);
            D(P_(lsx_, "q4m_g_scan"), {mtl::Arg::B(sxp_g_)}, 1, 1, 256);
            D(P_(lsx_, "q4m_g_scatter"), {mtl::Arg::B(b.ids), mtl::Arg::B(sxp_g_), mtl::Arg::V(sa)}, (npair + 255) / 256, 1, 256);
            D(P_(lsx_, "q4m_moe_gu_t"), {mtl::Arg::B(sx4_), mtl::Arg::B(sxd_), mtl::Arg::B(sxp_g_), mtl::Arg::B(sxp_xr_), mtl::Arg::B(sxp_gu_), mtl::Arg::V(sa)},
              (uint32_t) ((2 * NFF + 3) / 4), (uint32_t) nexp_, 128);
            D(P_(lsx_, "q4m_moe_act"), {mtl::Arg::B(sx4_), mtl::Arg::B(sxd_), mtl::Arg::B(b.ids), mtl::Arg::B(sxp_gu_), mtl::Arg::B(sxp_act_), mtl::Arg::V(sa)},
              npair, 1, (uint32_t) (32 * (NFF / 128)));
            D(P_(lsx_, "q4m_moe_dn_t"), {mtl::Arg::B(sx4_), mtl::Arg::B(sxd_), mtl::Arg::B(sxp_g_), mtl::Arg::B(sxp_act_), mtl::Arg::B(sxp_ye_), mtl::Arg::V(sa)},
              (uint32_t) ((N + 3) / 4), (uint32_t) nexp_, 128);
            D(P_(lsx_, "q4m_wsum"), {mtl::Arg::B(sxp_ye_), mtl::Arg::B(b.wts), mtl::Arg::B(b.yr), mtl::Arg::V(sa)}, (uint32_t) ((nT * N + 255) / 256), 1, 256);
            }
        } else {
        const int nent = nT * TOPK, nblk = (nent + 1023) / 1024;
        // this layer's tiles and the grid x each one is dispatched over, computed together (src/moe_tiles.h)
        const MoeTile gu2 = gu2_tile(eg.type), dn2 = dn2_tile(ed.type);
        PcMmPlanArgs pa{(uint32_t) nent, TOPK, (uint32_t) nexp_, (uint32_t) (b.v6 ? b.ms : b.tm), (uint32_t) nblk,
                        (uint32_t) (b.v3e ? moe_grid_x(NFF, b.gu3[1], b.gu3[3]) : moe_grid_x(NFF, gu2.tn)),
                        (uint32_t) (b.v3e ? moe_grid_x(N, b.dn3[1], b.dn3[3]) : moe_grid_x(N, dn2.tn))};
        const uint32_t nclr = (uint32_t) b.maxrows;
        D(P_(b.lib, "mm_clear"), {mtl::Arg::B(b.stok), mtl::Arg::V(nclr)}, (b.maxrows + 255) / 256, 1, 256);
        D(P_(b.lib, "mm_hist"), {mtl::Arg::B(b.ids), mtl::Arg::B(b.bcnt), mtl::Arg::V(pa)}, nblk, 1, 1024);
        D(P_(b.lib, b.v6 ? "mm_scan6" : "mm_scan"), {mtl::Arg::B(b.bcnt), mtl::Arg::B(b.boff), mtl::Arg::B(b.eoff), mtl::Arg::B(b.tiles), mtl::Arg::B(b.meta),
                                mtl::Arg::V(pa)}, 1, 1, nexp_);
        D(P_(b.lib, "mm_place"), {mtl::Arg::B(b.ids), mtl::Arg::B(b.wts), mtl::Arg::B(b.boff), mtl::Arg::B(b.eoff), mtl::Arg::B(b.stok),
                                 mtl::Arg::B(b.sw), mtl::Arg::B(b.pos), mtl::Arg::V(pa)}, nblk, 1, 1024);
        if (b.gu6) {
            const PcMmGroupArgs ga{(uint32_t) nexp_, (uint32_t) b.tm, (uint32_t) pc_gu6().sg, (uint32_t) pc_gu6().dsg};
            D(P_(b.lib, "mm_group"), {mtl::Arg::B(b.eoff), mtl::Arg::B(b.meta), mtl::Arg::B(b.groups), mtl::Arg::B(b.dgroups),
                                     mtl::Arg::V(ga)}, 1, 1, nexp_);
        }
        PcMmArgs ma{eg.offset, eu.offset, ed.offset, 0, 0, (uint32_t) ref::row_bytes(eg.type, N), (uint32_t) ref::row_bytes(ed.type, NFF),
                    N, NFF};
        ma.gu_stride = (uint64_t) ma.gu_row * NFF;
        ma.d_stride = (uint64_t) ma.d_row * N;
        const size_t ebase = moe_rebase(ma.gate_off, ma.up_off, ma.down_off);
        const uint32_t ne = N;
        const bool hg = had_gu(l), hd = had_dn(l);
        if (hg) had_rows(ds, b.lib, "pc:", b.mixed, 0, b.mixr, 0, nT, N, hsx_.handle ? &hsx_ : nullptr, false);
        mtl::Dispatch g;
        g.p = P_(b.lib, "mm_gather");
        g.args = {mtl::Arg::B(hg ? b.mixr : b.mixed), mtl::Arg::B(b.stok), mtl::Arg::B(b.XS), mtl::Arg::V(ne)};
        g.tg[0] = 256;
        g.indirect = &b.meta;
        g.ind_off = 8 * 4;
        ds.push_back(g);
        auto tl3 = [](const int* t) { return std::to_string(t[0]) + "_" + std::to_string(t[1]) + "_" + std::to_string(t[2]) + "_" + std::to_string(t[3]); };
        mtl::Dispatch gu;
        if (b.gu6) {
            const bool al = pc_gu6().al == 1 || (pc_gu6().al == 2 && eg.type == 22);   // 22: IQ2_S
            const std::string fn = (al ? "mm_gu6a_" : "mm_gu6_") + std::to_string(eg.type) + "_" + std::to_string(pc_gu6().ms) + "_32_32_" +
                                   std::to_string(pc_gu6().sg);
            gu.p = P_(b.lib, fn, mtl::Constants().b(7, true), fn + "#k4");
        } else if (b.v3e) {
            const std::string fn = b.v6 ? "mm_gu6r_" + std::to_string(eg.type) + "_" + std::to_string(b.ms) + "_" + std::to_string(b.gu3[1]) + "_" +
                                              std::to_string(b.gu3[2]) + "_" + std::to_string(b.gu3[3])   // upstream's ragged tiles (its mm_gu6: mm_gu6r in this tree)
                                 : b.tm > 16 ? "mm_gu4_" + std::to_string(eg.type) + "_" + std::to_string(b.tm / 16) +
                                                   tl3(b.gu3).substr(tl3(b.gu3).find('_'))
                                             : "mm_gu3_" + std::to_string(eg.type) + "_" + tl3(b.gu3);
            gu.p = P_(b.lib, fn, mtl::Constants().b(7, true), fn + "#k4");
        } else {
            const std::string fn = "mm_gu2_" + std::to_string(eg.type) + gu2.name;
            gu.p = P_(b.lib, fn, mtl::Constants().i(5, 0), fn + "#p0");
        }
        gu.args = {mtl::Arg::B(W_, ebase), mtl::Arg::B(b.XS), mtl::Arg::B(b.HS), mtl::Arg::B(b.tiles), mtl::Arg::V(ma)};
        gu.tg[0] = b.gu6 ? 32 * pc_gu6().sg : b.v3e ? 32 * b.gu3[3] : 64;
        gu.indirect = &b.meta;
        gu.ind_off = 2 * 4;
        if (b.gu6) { gu.args[3] = mtl::Arg::B(b.groups); gu.ind_off = 11 * 4; }
        ds.push_back(gu);
        if (hd) had_rows_ind(ds, b.lib, "pc:", b.HS, b.meta);
        mtl::Dispatch dn;
        if (b.gu6 && pc_gu6().dsg) {
            const std::string fn = "mm_down6_" + std::to_string(ed.type) + "_" + std::to_string(pc_gu6().ms) + "_" + std::to_string(pc_gu6().dtn) +
                                   "_32_" + std::to_string(pc_gu6().dsg);
            dn.p = P_(b.lib, fn, mtl::Constants().b(7, true), fn + "#k4");
        } else if (b.v3e) {
            const std::string fn = b.v6 ? "mm_down6r_" + std::to_string(ed.type) + "_" + std::to_string(b.ms) + "_" + std::to_string(b.dn3[1]) + "_" +
                                              std::to_string(b.dn3[2]) + "_" + std::to_string(b.dn3[3])
                                        : "mm_down3_" + std::to_string(ed.type) + "_" + tl3(b.dn3);
            dn.p = P_(b.lib, fn, mtl::Constants().b(7, true), fn + "#k4");
        } else {
            dn.p = P_(b.lib, "mm_down2_" + std::to_string(ed.type) + dn2.name);
        }
        dn.args = {mtl::Arg::B(W_, ebase), mtl::Arg::B(b.HS), mtl::Arg::B(b.YE), mtl::Arg::B(b.tiles), mtl::Arg::V(ma)};
        dn.tg[0] = b.gu6 && pc_gu6().dsg ? 32 * pc_gu6().dsg : b.v3e ? 32 * b.dn3[3] : 64;
        dn.indirect = &b.meta;
        dn.ind_off = 5 * 4;
        if (b.gu6 && pc_gu6().dsg) { dn.args[3] = mtl::Arg::B(b.dgroups); dn.ind_off = 14 * 4; }
        ds.push_back(dn);
        const uint32_t ca[4] = {(uint32_t) nT, N, TOPK, 0};
        D(P_(b.lib, "mm_combine"), {mtl::Arg::B(b.YE), mtl::Arg::B(b.pos), mtl::Arg::B(b.sw), mtl::Arg::B(b.yr), mtl::Arg::V(ca)},
          (nT * N + 255) / 256, 1, 256);
        }
        gemm(b.mixh, b.Wshg, b.gsh, nT, NFF, N);
        gemm(b.mixh, b.Wshu, b.ush, nT, NFF, N);
        const uint32_t nh = (uint32_t) nT * NFF;
        D(P_(b.lib, "swiglu_h"), {mtl::Arg::B(b.gsh), mtl::Arg::B(b.ush), mtl::Arg::B(b.hh), mtl::Arg::V(nh)}, (nh + 255) / 256, 1, 256);
        rot16(b.hh, NFF);
        gemm(b.hh, b.Wshd, b.ys, nT, N, NFF);
        gemm(b.mixh, b.Wsg, b.sgv, nT, 1, N);
        const uint32_t oa[2] = {(uint32_t) nT, N};
        D(P_(b.lib, "moe_out"), {mtl::Arg::B(b.yr), mtl::Arg::B(b.ys), mtl::Arg::B(b.sgv), mtl::Arg::B(b.bo), mtl::Arg::V(oa)},
          (nT * N + 255) / 256, 1, 256);
        if (taps_on_ && !tap_block_input_ && tap_slot_[l] >= 0) tap_dispatch(ds, l, b.R, b.bo, b.inj[cur_inj], tap_pro_buf(b.C + MAXT), nT);   // DFlash2
        if (l == 0 && ple_on_) {
            // layer 0's FFN write applied to R, then the PLE block (as the window: msl/ple.metal over nT rows)
            GrArgs a{N, HC, LR, (uint32_t) nT, 1u, eps_};
            D(P_(b.lib, "gr_norm"), {mtl::Arg::B(b.R), mtl::Arg::B(b.bo), mtl::Arg::B(b.inj[cur_inj]),
                                    mtl::Arg::B(W_, T("blk.1.hc_attn_norm.weight").offset), mtl::Arg::B(b.xn), mtl::Arg::V(a)},
              HC, nT, 256);
            act16(b.pemb, b.pembh, (size_t) nT * N);
            dq(T("blk.1.ple_key.weight"), b.Wpk);
            dq(T("blk.1.ple_value.weight"), b.Wpv);
            gemm(b.pembh, b.Wpk, b.pkey, nT, G_HCD, N);
            gemm(b.pembh, b.Wpv, b.pval, nT, N, N);
            struct PleArgs { uint32_t n_embd, hc; float eps; } pa2{N, HC, strata::kernels::NG_RMS_EPS};
            auto off = [&](const char* n) { return T(n).offset; };
            D(P(lple_, "ple_gnorm", {}, "ple_gnorm"), {mtl::Arg::B(b.pkey), mtl::Arg::B(W_, off("blk.1.ple_norm_key.weight")),
                                                       mtl::Arg::B(b.keyn), mtl::Arg::V(pa2)}, HC, nT, 256);
            D(P(lple_, "ple_gnorm", {}, "ple_gnorm"), {mtl::Arg::B(b.R), mtl::Arg::B(W_, off("blk.1.ple_norm_query.weight")),
                                                       mtl::Arg::B(b.qn), mtl::Arg::V(pa2)}, HC, nT, 256);
            D(P(lple_, "ple_gate_norm", {}, "ple_gate_norm"),
              {mtl::Arg::B(b.keyn), mtl::Arg::B(b.qn), mtl::Arg::B(b.pval), mtl::Arg::B(W_, off("blk.1.ple_norm_conv.weight")),
               mtl::Arg::B(b.gated), mtl::Arg::B(b.normW), mtl::Arg::V(pa2)}, HC, nT, 256);
            D(P(lple_, "ple_conv_add", {}, "ple_conv_add"),
              {mtl::Arg::B(pleHist_), mtl::Arg::B(b.normW), kw_arg(), mtl::Arg::B(b.gated),
               mtl::Arg::B(b.R), mtl::Arg::V(pa2)}, HC * N / 256, nT, 256);
        }
    }
    // every row's final residual (the last write applied): the drafter's prompt rows
    {
        if (rbf) {   // N1: back to fp32 for the final norm and every reader after it
            const uint32_t nr = (uint32_t) nT * HC * N;
            D(P_(b.lib, "r_f32"), {mtl::Arg::B(b.Rb), mtl::Arg::B(b.R), mtl::Arg::V(nr)}, (nr + 255) / 256, 1, 256);
        }
        GrArgs a{N, HC, LR, (uint32_t) nT, 1u, eps_};
        D(P_(b.lib, "gr_norm"), {mtl::Arg::B(b.R), mtl::Arg::B(b.bo), mtl::Arg::B(b.inj[cur_inj]),
                                mtl::Arg::B(W_, T("output_hc_norm.weight").offset), mtl::Arg::B(b.xn), mtl::Arg::V(a)}, HC, nT, 256);
    }
    // STRATA_PROMPT_KPROF=1 (test tooling): every dispatch alone in its own command buffer, its GPU time kept per kernel and
    // shape, a table at exit.  The chunk then runs once more as a whole, so the GDN state is advanced twice: profiling only.
    static const bool kprof = std::getenv("STRATA_PROMPT_KPROF") != nullptr;
    if (kprof && nT >= 1024) pc_kprof(ds, nT, pos0);
    static const bool hostpipe = [] { const char* e = std::getenv("STRATA_METAL_PROMPT_HOSTPIPE"); return !(e && std::string(e) == "0"); }();
    // (not beside R1, STRATA_METAL_PLE_AHEAD: its helper reads the same next rows, straight into the buffer the next chunk takes)
    if (hostpipe && !(ple_on_ && ple_ahead_mode() > 0) && next_tokens != nullptr && next_nT > 0 && g_embd_rows == nullptr) {
        const int32_t pv[2] = {nT >= 2 ? (int32_t) tokens[nT - 2] : ss.ple_prev[1], (int32_t) tokens[nT - 1]};
        const int64_t npos = pos0 + nT;
        pc_next_ = std::async(std::launch::async, [this, next_tokens, next_nT, npos, pv0 = pv[0], pv1 = pv[1]] {
            PcHost h;
            const int32_t pp[2] = {pv0, pv1};
            pc_host_rows(next_tokens, next_nT, npos, pp, h);
            return h;
        });
    }
    // STRATA_METAL_KPROF_PROMPT=R (timing tooling): every chunk of R rows or more runs with one encoder a dispatch and
    // a GPU timestamp at each end (run_timed: the same dispatches in the same order, so the same results), and the
    // chunk's kernels are printed by class with their FLOPs and bytes
    static const int kpr = std::getenv("STRATA_METAL_KPROF_PROMPT") ? std::atoi(std::getenv("STRATA_METAL_KPROF_PROMPT")) : 0;
    // R1: the next piece's PLE rows on the helper thread while the GPU runs this piece (joined before anything else
    // touches the table: the decode windows between pieces and the next piece gather their own rows)
    bool ahead = false;
    if (ple_on_ && ple_ahead_mode() > 0) {
        const int64_t* nx = nullptr;
        int nn = 0;
        if (pa_next_n_ > 0) {   // Window::prompt's own next chunk
            nx = pa_next_;
            nn = pa_next_n_;
        } else if (pa_hint_pos_ == pos0 + nT && !pa_hint_.empty()) {   // the driver's next piece (taken once)
            nx = pa_hint_.data();
            nn = (int) pa_hint_.size();
            pa_hint_pos_ = -1;
        }
        if (nx != nullptr && (size_t) nn * N * sizeof(float) <= ple_ahead_buf_.bytes) {
            int32_t pv[2] = {ss.ple_prev[0], ss.ple_prev[1]};
            ple_prev_after(tokens, nT, pv);   // what this piece's commit leaves in ss.ple_prev
            ple_ahead_.start(ss.ple.table, ss.ple.consts, nx, nn, pv, ple_ahead_buf_.as<float>());
            ++pa_.started;
            ahead = true;
        }
    }
    const double g = kpr > 0 && nT >= kpr ? pc_kprof(ds, nT, pos0, th1 - th0, th2 - th1, now_ms() - th2) : cx_->run(ds);
    static const bool hash_on = pc_env_on("STRATA_METAL_PC_HASH");
    if (hash_on) pc_hash(nT, pos0);
    if (ahead) {
        pa_.join_ms += ple_ahead_.join();
        pa_.helper_ms += ple_ahead_.gather_ms();
    }
    b.gpu_ms += 1000.0 * g;
    hp_ = 1 - hp_;
    // the host side of the commit: the PLE history (the last 9 normalized rows) and the n-gram context
    if (ple_on_) {
        using namespace strata::kernels;
        const float* nw = b.normW.as<float>();
        float* hist = pleHist_.as<float>();
        for (int c = 0; c < NG_HC_DIM; ++c) {
            float* col = hist + (size_t) c * NG_HIST;
            float tmp[NG_HIST * 2];
            int k = 0;
            const int keep_old = std::max(0, NG_HIST - nT);
            for (int r = NG_HIST - keep_old; r < NG_HIST; ++r) tmp[k++] = col[r];
            for (int t = std::max(0, nT - NG_HIST); t < nT; ++t) tmp[k++] = nw[(size_t) t * NG_HC_DIM + c];
            for (int r = 0; r < NG_HIST; ++r) col[r] = tmp[r];
        }
    }
    for (int t = 0; t < nT; ++t) {
        ss.ple_prev[0] = ss.ple_prev[1];
        ss.ple_prev[1] = (int32_t) tokens[t];
    }
    if (taps_on_ && !tap_deliver(tap_pro_, nT, pos0, err)) return false;   // DFlash2: the prompt rows the drafter looks at
    last_T_ = 0;   // nothing to commit
    return true;
}

// STRATA_METAL_PC_HASH=1 (tooling, read study 2): after each chunk, one line of hashes of what it left - the rows' final
// residual streams and their norm (R, xn), the QSA K/V, scales and indexer keys of its cells, every GDN state - so two
// builds or flag settings that read the same prompt from the same point can be compared byte for byte.  Host only,
// after the chunk's command buffer (about 15 ms a 2,048-row chunk); off: nothing runs.
static uint64_t pc_hash_bytes(const void* p, size_t n, uint64_t h) {
    const uint8_t* b = (const uint8_t*) p;
    uint64_t l[4] = {h ^ 0x9e3779b97f4a7c15ull, h + 1, h + 2, h + 3};
    size_t i = 0;
    for (; i + 32 <= n; i += 32)
        for (int k = 0; k < 4; ++k) {
            uint64_t w;
            std::memcpy(&w, b + i + 8 * k, 8);
            l[k] = (l[k] ^ w) * 0x100000001b3ull;
            l[k] ^= l[k] >> 29;
        }
    for (; i < n; ++i) l[0] = (l[0] ^ b[i]) * 0x100000001b3ull;
    uint64_t r = 0;
    for (int k = 0; k < 4; ++k) r = (r ^ l[k]) * 0xff51afd7ed558ccdull;
    return r;
}

void Window::pc_hash(int nT, int64_t pos0) {
    PromptBufs& b = pb_;
    const double t0 = now_ms();
    const size_t rows = (size_t) nT * HC * N * 4;
    const uint64_t hr = pc_hash_bytes(b.R.as<uint8_t>(), rows, 1), hx = pc_hash_bytes(b.xn.as<uint8_t>(), rows, 2);
    uint64_t hk = 3, hg = 4;
    const KvCell kv = kv_cell();
    for (size_t q = 0; q < kq_.size(); ++q) {
        hk = pc_hash_bytes(kq_[q].as<uint8_t>() + (size_t) pos0 * kv.k, (size_t) nT * kv.k, hk);
        hk = pc_hash_bytes(vq_[q].as<uint8_t>() + (size_t) pos0 * kv.v, (size_t) nT * kv.v, hk);
        hk = pc_hash_bytes(ksc_[q].as<uint8_t>() + (size_t) pos0 * kv.ks, (size_t) nT * kv.ks, hk);
        hk = pc_hash_bytes(vsc_[q].as<uint8_t>() + (size_t) pos0 * kv.vs, (size_t) nT * kv.vs, hk);
        hk = pc_hash_bytes(pooled_[q].as<uint8_t>() + (size_t) (pos0 / 4) * 512, (size_t) (nT / 4) * 512, hk);
    }
    for (size_t g = 0; g < gst_.size(); ++g) hg = pc_hash_bytes(gst_[g].as<uint8_t>(), gst_[g].bytes, hg);
    std::fprintf(stderr, "strata metal: pc hash: %d rows at cell %lld: R %016llx xn %016llx kv %016llx gdn %016llx (%.0f ms)\n", nT,
                 (long long) pos0, (unsigned long long) hr, (unsigned long long) hx, (unsigned long long) hk,
                 (unsigned long long) hg, now_ms() - t0);
}

// STRATA_METAL_KPROF_PROMPT: the chunk's dispatches through run_timed, then one line a kernel class (the pipeline; a
// dequantization by its tensor, a GEMM by its weight) with its GPU ms, share, FLOPs and bytes.  The expert GEMMs' rows
// (the plan's padded rows) and experts are read after the run: the LAST layer's, taken for every layer.
double Window::pc_kprof(const std::vector<mtl::Dispatch>& ds, int nT, int64_t pos0, double emb_ms, double ple_ms, double build_ms) {
    PromptBufs& b = pb_;
    std::vector<double> st, en;
    const double t0 = now_ms();
    const double g = cx_->run_timed(ds, st, en);
    const double wall = now_ms() - t0;
    ++b.kprof_n;
    std::map<uint64_t, std::string> tname;
    for (const auto& [k, v] : f_.tensors) {
        std::string n = k;
        if (n.rfind("blk.", 0) == 0) n = n.substr(n.find('.', 4) + 1);
        tname[v.offset] = n;
    }
    const std::map<const mtl::Buffer*, std::string> wname = {
        {&b.WD, "hc_down+inject"}, {&b.WU, "hc_up"}, {&b.Wqkv, "attn_qkv"}, {&b.Wz, "attn_gate"}, {&b.Wal, "ssm_alpha"},
        {&b.Wbe, "ssm_beta"}, {&b.Wout, "out"}, {&b.Wq, "attn_q"}, {&b.Wk, "attn_k"}, {&b.Wv, "attn_v"},
        {&b.Wiq, "indexer_q"}, {&b.Wik, "indexer_k"}, {&b.Wr, "router"}, {&b.Wsg, "shexp_gate_inp"},
        {&b.Wshg, "shexp_gate"}, {&b.Wshu, "shexp_up"}, {&b.Wshd, "shexp_down"}, {&b.Wpk, "ple_key"}, {&b.Wpv, "ple_value"}};
    // the last layer's plan: padded rows, tiles, experts touched
    const uint32_t* meta = b.meta.as<uint32_t>();
    const double tiles = meta[0], prow = meta[1];
    std::vector<char> seen(nexp_, 0);
    const int32_t* ids = b.ids.as<int32_t>();
    int nexp = 0;
    for (int i = 0; i < nT * TOPK; ++i)
        if (ids[i] >= 0 && ids[i] < nexp_ && !seen[(size_t) ids[i]]) { seen[(size_t) ids[i]] = 1; ++nexp; }
    const gguf::Tensor &eg = T("blk.0.ffn_gate_exps.weight"), &ed = T("blk.0.ffn_down_exps.weight");
    const double gu_bytes = 2.0 * (double) ref::row_bytes(eg.type, N) * NFF, d_bytes = (double) ref::row_bytes(ed.type, NFF) * N;
    struct Row { double ms = 0, flop = 0, bytes = 0; int n = 0; };
    std::map<std::string, Row> by;
    double busy = 0, gaps = 0;
    for (size_t i = 0; i < ds.size(); ++i) {
        const mtl::Dispatch& d = ds[i];
        std::string c = "?";
        auto pk = pkey_of_.find(d.p);
        if (pk != pkey_of_.end()) c = pk->second.substr(0, pk->second.find('#'));
        if (c.rfind("pc:", 0) == 0) c = c.substr(3);
        double flop = 0, bytes = 0;
        auto gemm_args = [&](size_t ai) {
            PcGemmArgs a{};
            if (ai < d.args.size() && d.args[ai].bytes.size() >= sizeof a) std::memcpy(&a, d.args[ai].bytes.data(), sizeof a);
            return a;
        };
        if (c.rfind("dq_f16_", 0) == 0) {
            PcDqArgs a{};
            std::memcpy(&a, d.args[2].bytes.data(), sizeof a);
            if (d.args[0].buf == &W_ && tname.count(d.args[0].off)) c += " " + tname[d.args[0].off];
            bytes = (double) a.row_bytes * a.n_out + 2.0 * a.n_in * a.n_out;
        } else if (c.rfind("gemm_f16_", 0) == 0) {
            const PcGemmArgs a = gemm_args(3);
            auto w = wname.find(d.args[1].buf);
            c += " " + (w != wname.end() ? w->second : std::string("?"));
            flop = 2.0 * a.M * a.N * a.K;
            bytes = 2.0 * a.M * a.K + 2.0 * a.N * a.K + 4.0 * a.M * a.N;
        } else if (c.rfind("gemm_hc_up", 0) == 0) {
            const PcGemmArgs a = gemm_args(5);
            flop = 2.0 * a.M * a.N * a.K;
            bytes = 2.0 * a.M * a.K + 2.0 * a.N * a.K + 6.0 * a.M * a.N / HC;
        } else if (c.rfind("mm_gu", 0) == 0) {
            flop = 2.0 * prow * N * 2.0 * NFF;
            bytes = nexp * gu_bytes + 2.0 * prow * N + 2.0 * prow * NFF;
        } else if (c.rfind("mm_down", 0) == 0) {
            flop = 2.0 * prow * NFF * N;
            bytes = nexp * d_bytes + 2.0 * prow * NFF + 4.0 * prow * N;
        }
        Row& r = by[c];
        r.ms += en[i] - st[i];
        r.flop += flop;
        r.bytes += bytes;
        ++r.n;
        busy += en[i] - st[i];
        if (i > 0) gaps += std::max(0.0, st[i] - en[i - 1]);
    }
    std::vector<std::pair<double, std::string>> rows;
    for (const auto& [c, r] : by) rows.push_back({r.ms, c});
    std::sort(rows.rbegin(), rows.rend());
    std::fprintf(stderr, "strata metal kprof prompt: chunk %d: %d rows at cell %lld, %zu dispatches, GPU %.2f ms (kernels %.2f, gaps "
                         "between encoders %.2f), wall %.1f ms; host rows before it: embedding %.1f ms, PLE rows %.1f ms, the "
                         "dispatch list %.1f ms; last layer's plan: %d of %d experts, %.0f padded rows in %.0f tiles (%.1f rows an expert)\n",
                 b.kprof_n, nT, (long long) pos0, ds.size(), 1000.0 * g, busy, gaps, wall, emb_ms, ple_ms, build_ms, nexp, nexp_, prow,
                 tiles, nexp ? (double) nT * TOPK / nexp : 0.0);
    for (const auto& [m, c] : rows) {
        const Row& r = by[c];
        char extra[128] = "";
        if (r.flop > 0 || r.bytes > 0)
            std::snprintf(extra, sizeof extra, "  %8.1f GFLOP %6.2f TFLOPS  %7.3f GB %6.1f GB/s", r.flop * 1e-9,
                          m > 0 ? r.flop / (m * 1e-3) * 1e-12 : 0.0, r.bytes * 1e-9, m > 0 ? r.bytes / (m * 1e-3) * 1e-9 : 0.0);
        std::fprintf(stderr, "strata metal kprof prompt: %9.3f ms %5.1f%%  x%-4d %-34s%s\n", m, 100.0 * m / busy, r.n, c.c_str(), extra);
    }
    return g;
}

// W2: the bytes pc_setup(C) allocates from nothing (pc_count_: no buffer made, pb_ untouched)
size_t Window::pc_bytes(int C, bool alias) {
    size_t n = 0;
    pc_count_ = &n;
    pc_noalias_ = !alias;
    pc_setup(C);
    pc_count_ = nullptr;
    pc_noalias_ = false;
    return n;
}

// the prompt chain's chunk rows (Window::prompt; init_slots makes the prompt buffers at it, window_prompt_chunk reads it).
// W2 (STRATA_METAL_PROMPT_CHUNK_FIT=1 or 2): init_slots decides between 2,048 and STRATA_METAL_PROMPT_CHUNK by memory and
// sets g_prompt_chunk; from then on every caller reads that
int g_prompt_chunk = 0;
static int prompt_chunk_cap() {
    if (g_prompt_chunk > 0) return g_prompt_chunk;
    const char* e = std::getenv("STRATA_METAL_PROMPT_CHUNK");
    return std::max(64, std::min(8192, e ? std::atoi(e) : 2048));
}

bool Window::prompt(const int64_t* tokens, int64_t n, int64_t pos0,
                    const std::function<bool(const float*, int64_t, int64_t, std::string&)>& on_chunk, std::string& err) {
    if (bpending_) { err = "metal window: a batch window is not committed"; return false; }
    const int C = prompt_chunk_cap();   // (not cached: W2 sets it at init_slots)
    if (!pc_setup((int) std::min<int64_t>(C, std::max<int64_t>(n, 64)))) { err = "metal prompt: setup failed"; return false; }
    const double t0 = now_ms();
    pb_.gpu_ms = pb_.host_ms = pb_.mtp_ms = pb_.hidden_ms = pb_.emb_ms = pb_.ple_ms = 0;
    struct MtpJoin { Window* w; ~MtpJoin() { w->mtp_wait(); w->pc_drain(); } } mtp_join{this};   // (every way out waits for the drafter's last rows)
    const auto pa0 = pa_;
    const auto pf0 = pf_;
    const int64_t mk_rows0 = mk_.rows, mk_skip0 = mk_.skipped;
    struct NextOff {   // R1: Window::prompt's next chunk is only valid inside this call
        Window* w;
        ~NextOff() { w->pa_next_ = nullptr; w->pa_next_n_ = 0; }
    } next_off{this};
    for (int64_t c = 0; c < n; c += C) {
        const int nT = (int) std::min<int64_t>(C, n - c);
        if (pos0 + c + nT + 1 >= max_cells_) { err = "metal prompt: the prompt runs past the context"; return false; }
        if (ple_ahead_mode() > 0) {   // R1: the next chunk of this call, read ahead while the GPU runs this one
            const int64_t nc = c + C < n ? std::min<int64_t>(C, n - c - C) : 0;
            pa_next_ = nc > 0 ? tokens + c + C : nullptr;
            pa_next_n_ = (int) nc;
        }
        const int next_nT = (int) std::min<int64_t>(C, n - c - nT);
        if (!pc_chunk(tokens + c, nT, pos0 + c, err, next_nT > 0 ? tokens + c + nT : nullptr, next_nT)) return false;
        if (on_chunk) {
            const double tm0 = now_ms();
            mpsrc_ = &pb_.R;   // the drafter's prompt rows are this chunk's final residuals
            const bool ok = on_chunk(nullptr, nT, pos0 + c, err);
            mpsrc_ = nullptr;
            if (mtp_async_) std::swap(pb_.R, pb_.R2);   // the drafter's rows are still reading this chunk's residuals: the next chunk writes the other
            pb_.mtp_ms += now_ms() - tm0;
            if (!ok) return false;
        }
    }
    if (std::getenv("STRATA_METAL_TRACE") || std::getenv("STRATA_METAL_PROFILE"))
        std::fprintf(stderr, "strata metal: prompt %lld tokens in %.1f ms (GPU %.1f ms, host rows %.1f ms [+%.1f ms beside the GPU; embeddings %.1f, PLE %.1f], drafter rows %.1f ms) "
                             "-> %.1f tok/s\n", (long long) n, now_ms() - t0, pb_.gpu_ms, pb_.host_ms, pb_.hidden_ms, pb_.emb_ms, pb_.ple_ms, pb_.mtp_ms,
                     1000.0 * (double) n / (now_ms() - t0));
    if (mtp_window_on() && (std::getenv("STRATA_METAL_TRACE") || std::getenv("STRATA_METAL_PROFILE")))
        std::fprintf(stderr, "strata metal: drafter rows (R2a): %lld tokens at cell %lld: %lld rows computed, %lld skipped "
                             "(in all: %lld computed, %lld skipped)\n", (long long) n, (long long) pos0,
                     (long long) (mk_.rows - mk_rows0), (long long) (mk_.skipped - mk_skip0), (long long) mk_.rows,
                     (long long) mk_.skipped);
    if (ple_ahead_mode() > 0 && (ple_ahead_mode() == 2 || std::getenv("STRATA_METAL_TRACE") || std::getenv("STRATA_METAL_PROFILE")))
        std::fprintf(stderr, "strata metal: PLE ahead%s: %lld tokens: %lld pieces started ahead, %lld used, %lld dropped; "
                             "checked %lld, %lld bytes differ; helper %.1f ms, join waited %.1f ms (in all: %lld used, %lld "
                             "dropped, checked %lld, %lld bytes differ)\n", ple_ahead_mode() == 2 ? " check" : "",
                     (long long) n, (long long) (pa_.started - pa0.started), (long long) (pa_.used - pa0.used),
                     (long long) (pa_.dropped - pa0.dropped), (long long) (pa_.checked - pa0.checked),
                     (long long) (pa_.bad - pa0.bad), pa_.helper_ms - pa0.helper_ms, pa_.join_ms - pa0.join_ms,
                     (long long) pa_.used, (long long) pa_.dropped, (long long) pa_.checked, (long long) pa_.bad);
    if (pf_.used + pf_.dropped > pf0.used + pf0.dropped && (std::getenv("STRATA_METAL_TRACE") || std::getenv("STRATA_METAL_PROFILE")))
        std::fprintf(stderr, "strata metal: PLE first (R1b): %lld tokens at cell %lld: the first piece's rows %s; helper %.1f ms, "
                             "the piece waited %.1f ms (in all: %lld started, %lld used, %lld dropped)\n", (long long) n,
                     (long long) pos0, pf_.used > pf0.used ? "read while the slots decoded" : "dropped (other row ids)",
                     pf_.helper_ms - pf0.helper_ms, pf_.join_ms - pf0.join_ms, (long long) pf_.started, (long long) pf_.used,
                     (long long) pf_.dropped);
    return true;
}

// R1b: a read's first piece (window_prompt_first): its first chunk's rows started on the helper's own table now, from
// the state the window holds (its ss.ple_prev); the chunk at pos0 takes them only for exactly its own row ids
bool Window::prompt_first(const int64_t* tokens, int64_t n, int64_t pos0) {
    if (!ple_first_.on() || !ple_on_ || stream_ || tokens == nullptr || n <= 0 || !ple_first_buf_.ptr || !ss_) return false;
    const int k = (int) std::min<int64_t>(n, prompt_chunk_cap());
    if ((size_t) k * N * sizeof(float) > ple_first_buf_.bytes) return false;
    const int32_t pv[2] = {ss_->ple_prev[0], ss_->ple_prev[1]};
    ple_first_.start(ss_->ple.consts, tokens, k, pv, pos0, ple_first_buf_.as<float>());
    ++pf_.started;
    return true;
}

// R1: the driver's next piece (window_prompt_ahead): its first chunk's tokens, read ahead by the chunk that ends at pos0
void Window::prompt_ahead(const int64_t* tokens, int64_t n, int64_t pos0) {
    if (ple_ahead_mode() <= 0 || !ple_on_ || stream_ || tokens == nullptr || n <= 0) return;
    const int64_t k = std::min<int64_t>(n, prompt_chunk_cap());
    pa_hint_.assign(tokens, tokens + k);
    pa_hint_pos_ = pos0;
}
