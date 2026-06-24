import csv, re, sys

results_dir = "/home/jiaqsun/worklog/txyun/results"

# 1) default us from run_default.log
default_us = {}
pat = re.compile(r"\((\d+),\s*65536,\s*1536\)\s*\|\s*([0-9.]+)\s*\|")
with open(f"{results_dir}/run_default.log") as f:
    for line in f:
        m = pat.search(line)
        if m:
            default_us[int(m.group(1))] = float(m.group(2))

# 2) tuned us + backend from tuned csv
tuned = {}
with open(f"{results_dir}/a8w8_blockscale_bpreshuffle_tuned_gemm.csv") as f:
    for row in csv.DictReader(f):
        tuned[int(row["M"])] = (float(row["us"]), row["libtype"], row["kernelId"])

rows = []
for M in sorted(tuned):
    if M not in default_us:
        continue
    d = default_us[M]
    t, lib, kid = tuned[M]
    speedup = d / t if t else 0
    rows.append((M, d, t, lib, speedup))

# print table
print(f"{'M':>6} | {'default_us':>10} | {'tuned_us':>9} | {'backend':>7} | {'speedup':>8} | {'省时%':>6}")
print("-" * 62)
tot_d = tot_t = 0.0
for M, d, t, lib, sp in rows:
    tot_d += d; tot_t += t
    print(f"{M:>6} | {d:>10.2f} | {t:>9.2f} | {lib:>7} | {sp:>7.2f}x | {(1-t/d)*100:>5.1f}%")

print("-" * 62)
import statistics
sps = [r[4] for r in rows]
print(f"shape 数: {len(rows)}")
print(f"平均加速比(各shape等权): {statistics.mean(sps):.2f}x  (中位 {statistics.median(sps):.2f}x, 最大 {max(sps):.2f}x, 最小 {min(sps):.2f}x)")
print(f"默认总耗时: {tot_d:.1f} us -> tuned 总耗时: {tot_t:.1f} us  => 总体 {tot_d/tot_t:.2f}x, 省时 {(1-tot_t/tot_d)*100:.1f}%")

# save csv
with open(f"{results_dir}/speedup_default_vs_tuned.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["M", "N", "K", "default_us", "tuned_us", "tuned_backend", "speedup", "time_saved_pct"])
    for M, d, t, lib, sp in rows:
        w.writerow([M, 65536, 1536, f"{d:.3f}", f"{t:.3f}", lib, f"{sp:.3f}", f"{(1-t/d)*100:.1f}"])
print(f"\n已保存: {results_dir}/speedup_default_vs_tuned.csv")
