# The step estimate for the int8 path at 8 rows: for each large dense matrix in the 8-row kernel profile, its
# time in the step now, against the best bench-12 kernel for its scale kind at its shape, times the measured
# in-step factor of the lane (Q3_K: 108.8/95.2 and 68.1/61.2).  Only 16-row kernels, so rows 8-15 can carry the
# low halves of the 8 tokens activations (near-float precision).
#   python3 mx8_step_est.py <the 8-row kprof engine.log> <the mx8_bench bench log>
import re, sys, collections
kprof, bench = sys.argv[1], sys.argv[2]
F = (108.8 / 95.2 + 68.1 / 61.2) / 2
SHAPE = {"attn_qkv": (10240, 2560), "attn_gate": (6144, 2560), "attn_q": (12288, 2560),
         "ssm_out": (2560, 6144), "attn_output": (2560, 6144), "output": (248320, 2560)}
# ggml type -> (name, scale kind); kinds: 256 = Q3_K, 64 = Q2_0 (timed as 32, an upper bound), 32 = IQ4_XS,
# "32o" = Q4_K/Q5_K (scale + offset per 32).  Q6_K has an int8 form too (a scale per 16, mx8_gemv_14), but
# mx8_bench has never timed a k16 kernel, so this estimator still has no number to price it with.
TY = {11: ("Q3_K", "k256"), 42: ("Q2_0", "k32"), 23: ("IQ4_XS", "k32"), 12: ("Q4_K", "k32o"),
      13: ("Q5_K", "k32o"), 14: ("Q6_K", None)}
SCB = {"k256": 2 / 256, "k32": 2 / 32, "k32o": 4 / 32}
best = {}
for ln in open(bench):
    m = re.match(r"bench (mx_skq_16_\S+)_(k\d+o?)\s+(\d+)x(\d+) 8 tok: ([\d.]+) us", ln)
    if not m: continue
    key = (m.group(2), int(m.group(3)), int(m.group(4))); t = float(m.group(5))
    if key not in best or t < best[key][0]: best[key] = (t, m.group(1))
rows, tot_now, tot_new, mem = [], 0.0, 0.0, 0.0
for ln in open(kprof):
    m = re.search(r"kprof:\s+([\d.]+) ms\s+[\d.]+%\s+gemv_(\d+)_\S+ (\S+)\.weight x(\d+)", ln)
    if not m or m.group(3) not in SHAPE: continue
    ms, ty, name, cnt = float(m.group(1)), int(m.group(2)), m.group(3), int(m.group(4))
    if ty not in TY: continue
    N, K = SHAPE[name]; fmt, kind = TY[ty]
    if kind is None:
        rows.append((name, fmt, cnt, ms, ms, "no int8 form")); tot_now += ms; tot_new += ms; continue
    bn = N if (N, K) in [(10240, 2560), (6144, 2560), (2560, 6144)] else 10240
    t, kern = best[(kind, bn, K)]
    t *= N / bn                                        # attn_q and the lm head: scaled from 10240 rows
    new = t * F * cnt / 1000
    rows.append((name, fmt, cnt, ms, new, kern)); tot_now += ms; tot_new += new
    mem += N * K * (1 + SCB[kind]) * cnt
print(f"in-step factor {F:.3f}")
for r in rows: print(f"{r[0]:12s} {r[1]:7s} x{r[2]:<3d} now {r[3]:6.3f} ms  int8 {r[4]:6.3f} ms  saves {r[3]-r[4]:6.3f}  ({r[5]})")
print(f"total now {tot_now:.3f} ms, int8 {tot_new:.3f} ms, saves {tot_now - tot_new:.3f} ms of 41.95 "
      f"({(tot_now - tot_new) / 41.95 * 100:.1f}%), step {41.95 - (tot_now - tot_new):.2f} ms, "
      f"{41.95 / (41.95 - (tot_now - tot_new)):.3f}x; int8 copies {mem / 1e9:.2f} GB")
