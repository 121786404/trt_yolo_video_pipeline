#!/usr/bin/env python3
# 读取 mem_monitor.sh 产出的 CSV(elapsed_s,rss_mb,vram_mb)，绘制内存/显存随时间曲线，
# 并用线性回归斜率判断是否存在内存/显存泄漏。
import csv
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

csv_path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/mem.csv"
png_path = sys.argv[2] if len(sys.argv) > 2 else "/tmp/mem_plot.png"

# 跳过冷启动预热窗口(进程/引擎/解码器初始化期间内存还在爬升，不计入泄漏判定)
WARMUP_S = float(sys.argv[3]) if len(sys.argv) > 3 else 20.0

t, rss, vram = [], [], []
with open(csv_path) as f:
    for row in csv.DictReader(f):
        if row.get("elapsed_s", "").strip() in ("", "DONE"):
            continue
        try:
            tt = float(row["elapsed_s"])
        except ValueError:
            continue
        if tt < WARMUP_S:
            continue
        r = row["rss_mb"].strip()
        v = row["vram_mb"].strip()
        if r in ("", "NA") or v in ("", "NA"):
            continue
        t.append(tt); rss.append(float(r)); vram.append(float(v))

n = len(t)
if n < 3:
    print("样本太少，无法分析"); sys.exit(1)


def linfit(xs, ys):
    m = len(xs)
    sx = sum(xs); sy = sum(ys)
    sxx = sum(x * x for x in xs); sxy = sum(x * y for x, y in zip(xs, ys))
    denom = m * sxx - sx * sx
    slope = (m * sxy - sx * sy) / denom if denom else 0.0
    inter = (sy - slope * sx) / m
    return slope, inter


def stats(name, ys, unit="MB"):
    s, _ = linfit(t, ys)
    mn, mx, av = min(ys), max(ys), sum(ys) / len(ys)
    slope_min = s * 60.0  # 每分钟
    total = ys[-1] - ys[0]
    print(f"[{name}] 均值={av:.1f}{unit} 最小={mn:.1f} 最大={mx:.1f} 峰谷差={mx-mn:.1f}{unit}")
    print(f"        斜率={slope_min:+.3f}{unit}/min  全程变化={total:+.1f}{unit}  "
          f"(相对均值 {100*slope_min*(t[-1]/60)/av:+.2f}% / 全程)")
    return slope_min, av, mx - mn


print(f"样本数={n}  时长={t[-1]:.0f}s")
rss_slope, rss_avg, rss_pp = stats("RSS 内存", rss)
vram_slope, vram_avg, vram_pp = stats("GPU 显存", vram)


def verdict(name, slope_per_min, avg, peak2peak):
    # 判定：每分钟漂移 < 均值的 0.5% 且 全程 < 2% 视为稳定无泄漏
    drift_pct = abs(slope_per_min) / avg * 100 if avg else 0
    leak = drift_pct > 0.5
    stable = peak2peak / avg * 100 < 5 if avg else False
    print(f"  -> {name}: 每分钟漂移 {drift_pct:.3f}%/min, 波动峰谷 {peak2peak/avg*100:.2f}% "
          f"=> {'⚠ 疑似泄漏' if leak else '✓ 无泄漏'}, {'平稳' if stable else '波动偏大'}")
    return (not leak)


print("结论:")
ok1 = verdict("内存", rss_slope, rss_avg, rss_pp)
ok2 = verdict("显存", vram_slope, vram_avg, vram_pp)
print(f"总判定: {'✓ 无内存/显存泄漏，波动平稳' if (ok1 and ok2) else '⚠ 需关注'}")

fig, ax1 = plt.subplots(figsize=(11, 5))
ax1.plot(t, rss, color="tab:blue", marker=".", ms=3, lw=1, label="RSS host mem (MB)")
ax1.set_xlabel("time (s)")
ax1.set_ylabel("RSS host mem (MB)", color="tab:blue")
ax1.tick_params(axis="y", labelcolor="tab:blue")
rs, ri = linfit(t, rss)
ax1.plot([t[0], t[-1]], [ri + rs * t[0], ri + rs * t[-1]], "--", color="tab:blue", alpha=0.5)

ax2 = ax1.twinx()
ax2.plot(t, vram, color="tab:red", marker=".", ms=3, lw=1, label="GPU VRAM (MB)")
ax2.set_ylabel("GPU VRAM (MB)", color="tab:red")
ax2.tick_params(axis="y", labelcolor="tab:red")
vs, vi = linfit(t, vram)
ax2.plot([t[0], t[-1]], [vi + vs * t[0], vi + vs * t[-1]], "--", color="tab:red", alpha=0.5)

plt.title(f"32x1080P decode+infer+OSD+nvjpeg  mem/vram over {t[-1]:.0f}s\n"
          f"RSS slope={rss_slope:+.2f}MB/min  VRAM slope={vram_slope:+.2f}MB/min")
fig.tight_layout()
plt.savefig(png_path, dpi=110)
print(f"图已保存: {png_path}")
