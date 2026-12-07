

# -*- coding: utf-8 -*-
"""
三幅 PSF 差异图，统一色标，一张图。
0 / 5 / 15 = 三种噪声水平下估计出的 PSF。

只做三件事：
  1. 算 D = PSF_true - PSF_est
  2. 三幅共用一根 colorbar（对称对数色标：零附近线性、外围压缩，
     这样噪声 0 那幅的弱结构也能看见，同时三幅量级可比）
  3. 输出 PDF + 600dpi PNG
想换成普通线性色标，把下面 MODE 改成 'linear' 即可。
"""

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm, TwoSlopeNorm
from pathlib import Path

DATA = Path(r"model_CBMap")
OUT = Path(r"psf_fig")
MODE = "linear"           # 'symlog' 或 'linear'
NOISE = ["0", "5", "15"]  # 噪声水平
FILES = ["conv_kernel_0.npy", "conv_kernel_5.npy", "conv_kernel_15.npy"]


MODE = "linear"       # 差异图色标：'symlog'（推荐）或 'linear'
CMAP_PSF = "magma"    # PSF 本体的色图
CMAP_DIFF = "RdBu_r"  # 差异图的发散色图
FILL_GAP = True       # True: 下排左空格放中心剖面曲线；False: 留空
DPI = 600

mpl.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "stix", "font.size": 8,
    "axes.titlesize": 8.5, "pdf.fonttype": 42, "image.interpolation": "nearest",
})

# ================== 读数据 ==================
psf = np.load("kernel_1.npy").astype(float)
ests = [np.load(DATA / f).astype(float) for f in FILES]
ests = [e[0][0] if e.ndim > 2 else e for e in ests]
diffs = [psf - e for e in ests]
compare = [psf]+ests

# ---- 色标范围：上排用 PSF 的公共量程，下排用 ±max|Δ| ----
vmax_p = max(psf.max(), max(e.max() for e in ests))
vmin_p = min(0.0, psf.min(), min(e.min() for e in ests))
M = max(np.abs(d).max() for d in diffs)      # 差异图统一上限
th = 0.1 * M                                 # 对称对数的线性区

norm_d = (SymLogNorm(linthresh=th, base=10, vmin=-M, vmax=M) if MODE == "symlog"
          else TwoSlopeNorm(vcenter=0, vmin=-M, vmax=M))

# ================== 版面 ==================
fig = plt.figure(figsize=(7.08, 3.75))
GS = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 1, 0.085],
                      wspace=0.06, hspace=0.42,
                      left=0.045, right=0.975, top=0.90, bottom=0.09)

ax_psf = [fig.add_subplot(GS[0, i]) for i in range(4)]
ax_dif = [fig.add_subplot(GS[1, i + 1]) for i in range(3)]
ax_cb_p = fig.add_subplot(GS[0, 4])
ax_cb_d = fig.add_subplot(GS[1, 4])

tags = ["(e)", "(f)", "(g)", "(h)"] if FILL_GAP else ["(e)", "(f)", "(g)"]

diff_tags = tags[1:] if FILL_GAP else tags

# ---- 上排：PSF 本体 ----
for i, (ax, im_data, title, tag) in enumerate(zip(
        ax_psf, [psf] + ests,
        ["True PSF"] + [f"PSF (noise {n})" for n in NOISE],
        ["(a)", "(b)", "(c)", "(d)"])):
    im = ax.imshow(im_data, vmin=vmin_p, vmax=vmax_p)
    ax.set_title(title, pad=3)
    ax.set_xticks([]), ax.set_yticks([])
    ax.text(0.04, 0.96, tag, transform=ax.transAxes, va="top", fontsize=8,
            bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=.8))

# ---- 下排：差异图 ----
for j, (ax, d, n, tag) in enumerate(zip(ax_dif, diffs, NOISE, diff_tags)):
    imd = ax.imshow(d, cmap=CMAP_DIFF, norm=norm_d)
    rmse = np.sqrt((d ** 2).mean())
    ax.set_title(f"$\\Delta$ (noise {n})", pad=3)
    ax.set_xticks([]), ax.set_yticks([])
    ax.text(0.04, 0.96, tag, transform=ax.transAxes, va="top", fontsize=8,
            bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=.8))
    ax.text(0.04, 0.04, f"RMSE = {rmse:.1e}", transform=ax.transAxes,
            va="bottom", fontsize=7,
            bbox=dict(boxstyle="square,pad=0.2", fc="white", ec="0.6", lw=.4))

# ---- 下排左空格：差异图的中心剖面曲线 ----
if FILL_GAP:
    ax_p = fig.add_subplot(GS[1, 0])
    c = psf.shape[0] // 2
    x = np.arange(psf.shape[1])
    for d, n, col in zip(diffs, NOISE, ["#E69F00", "#0072B2", "#D55E00"]):
        ax_p.plot(x, d[c], color=col, lw=0.9, label=f"noise {n}")
    ax_p.axhline(0, color="0.4", lw=0.6, ls="--")
    ax_p.set_title("central cut of $\\Delta$", pad=3)
    ax_p.set_xlabel("pixel", fontsize=7)
    ax_p.tick_params(labelsize=6)
    ax_p.legend(fontsize=6, frameon=False, labelspacing=0.2)
    ax_p.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    ax_p.yaxis.get_offset_text().set_fontsize(6)
    ax_p.text(0.04, 0.96, tags[0], transform=ax_p.transAxes, va="top",
              fontsize=8, bbox=dict(boxstyle="square,pad=0.15", fc="white",
                                    ec="none", alpha=.8))

# ---- 两根 colorbar ----
cbp = fig.colorbar(im, cax=ax_cb_p)

cbp.ax.tick_params(labelsize=6.5)
cbp.ax.yaxis.get_offset_text().set_fontsize(6.5)
cbp.formatter.set_powerlimits((-2, 2))

cbd = fig.colorbar(imd, cax=ax_cb_d)


cbd.ax.tick_params(labelsize=6.5)
cbd.ax.yaxis.get_offset_text().set_fontsize(6.5)
cbd.formatter.set_powerlimits((-2, 2))
cbd.update_ticks()          # 让刻度和格式立即生效


# ================== 输出 ==================
OUT.mkdir(exist_ok=True)
fig.savefig(OUT / "psf_7panel.pdf", bbox_inches="tight")
fig.savefig(OUT / "psf_7panel.png", dpi=DPI, bbox_inches="tight")

print(f"PSF 峰值 {psf.max():.3e} | 统一差异色标 ±{M:.2e}")
for n, d in zip(NOISE, diffs):
    print(f"  noise {n:>2}: RMSE={np.sqrt((d**2).mean()):.3e} "
          f"(峰值 {np.sqrt((d**2).mean())/psf.max()*100:.2f}%)")
print("已保存:", OUT / "psf_7panel.pdf / .png")

plt.figure()
plt.imshow(psf)
plt.colorbar()
# 1. 关闭坐标轴（去掉刻度、边框）
plt.axis('off')
plt.title('Designed PSF')
# 2. 保存时去除四周的留白（白框）
plt.savefig('psf.png', bbox_inches='tight', pad_inches=0, dpi=300)
