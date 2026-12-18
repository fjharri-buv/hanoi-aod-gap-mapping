"""Hình minh họa đơn giản cho tài liệu tiếng Việt (docs/vi/Vietnamese.md).

Chạy từ thư mục gốc của repo:  python docs/vi/make_figures.py
- Vẽ các hình "đồ chơi" (toy) giải thích khái niệm: pixel, ngưỡng, IDW, IoU, U-Net, bootstrap...
- Xuất các hình kết quả thật từ notebook demo (notebooks/demo_end_to_end.ipynb) ra file PNG.
Không chấm điểm lại gì; chỉ dùng dữ liệu validation và kết quả đã lưu.
"""
from pathlib import Path
import base64, json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.patches import FancyArrowPatch, Rectangle, Circle

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / 'images'
OUT.mkdir(exist_ok=True)
AOD = LinearSegmentedColormap.from_list('aod', ['#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0e3d7e'])
AOD.set_bad('#d9d9d9')
BLUE, ORANGE, GREEN, YELLOW, PURPLE, GRAY, RED = '#257de0', '#f47230', '#00b894', '#f2a600', '#6a4ce2', '#e7e7e7', '#e0457b'
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 110})
T = 0.462
rng = np.random.default_rng(7)


def save(fig, name):
    fig.savefig(OUT / f'{name}.png', bbox_inches='tight', dpi=130); plt.close(fig); print('saved', name)


def smooth_field(n=16, seed=3):
    r = np.random.default_rng(seed)
    y, x = np.mgrid[0:n, 0:n] / n
    f = 0.30 + 0.35 * np.exp(-((x - 0.65) ** 2 + (y - 0.35) ** 2) / 0.08) + 0.04 * r.standard_normal((n, n))
    return np.clip(f, 0.05, 1.0)


def pixels():
    f = smooth_field(8)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    axes[0].imshow(smooth_field(64, 1), cmap=AOD, vmin=0.1, vmax=0.8); axes[0].set_title('Ảnh AOD 64 × 64 pixel\n(mỗi pixel = 1 km × 1 km)')
    axes[0].add_patch(Rectangle((20, 20), 8, 8, fill=False, ec=RED, lw=2.5))
    axes[1].imshow(f, cmap=AOD, vmin=0.1, vmax=0.8)
    for i in range(8):
        for j in range(8):
            axes[1].text(j, i, f'{f[i, j]:.2f}', ha='center', va='center', fontsize=8, color='white' if f[i, j] > 0.5 else 'black')
    axes[1].set_title('Phóng to ô đỏ: mỗi pixel là MỘT con số AOD\n(càng đậm = không khí càng mờ)')
    for a in axes: a.set_xticks([]); a.set_yticks([])
    save(fig, 'v01_pixel_la_gi')


def threshold():
    f = smooth_field(64, 2)
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8))
    axes[0].imshow(f, cmap=AOD, vmin=0.1, vmax=0.8); axes[0].set_title('Ảnh AOD (giá trị liên tục)')
    for ax, t in zip(axes[1:], (0.35, 0.462, 0.55)):
        ax.imshow(f >= t, cmap=ListedColormap([GRAY, BLUE])); ax.set_title(f'Ngưỡng {t}: xanh = "cao"\n({(f >= t).mean():.0%} pixel là cao)')
    for a in axes: a.set_xticks([]); a.set_yticks([])
    fig.suptitle('Áp ngưỡng (threshold): biến ảnh số thành ảnh 2 màu cao / không cao. Dự án dùng ngưỡng 0.462', y=1.04)
    save(fig, 'v02_nguong')


def idw():
    n = 12
    truth = smooth_field(n, 5)
    known = np.zeros((n, n), bool); known[rng.integers(0, n, 14), rng.integers(0, n, 14)] = True
    target = (6, 5); known[target] = False
    pts = np.argwhere(known)
    d = np.hypot(pts[:, 0] - target[0], pts[:, 1] - target[1]); order = np.argsort(d)[:8]
    w = 1 / d[order] ** 2; w /= w.sum()
    val = (w * truth[known][order]).sum()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw=dict(width_ratios=[1.1, 1]))
    ax = axes[0]
    ax.imshow(np.where(known, truth, np.nan), cmap=AOD, vmin=0.1, vmax=0.8)
    ax.add_patch(Rectangle((target[1] - 0.5, target[0] - 0.5), 1, 1, fill=False, ec=RED, lw=3))
    ax.text(target[1], target[0], '?', ha='center', va='center', color=RED, fontsize=16, fontweight='bold')
    for k, (r, c) in enumerate(pts[order]):
        ax.annotate('', xy=(target[1], target[0]), xytext=(c, r), arrowprops=dict(arrowstyle='->', color='k', lw=0.5 + 8 * w[k]))
        ax.text(c, r - 0.45, f'{w[k]:.0%}', ha='center', fontsize=8, color='k')
    ax.set_title('IDW: "?" = trung bình có trọng số của\n8 pixel nhìn thấy gần nhất (mũi tên dày = gần hơn)', fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])
    ax = axes[1]
    ax.bar(range(8), w, color=BLUE); ax.set_xticks(range(8), [f'{x:.1f}' for x in d[order]])
    ax.set_xlabel('khoảng cách tới pixel "?" (pixel)'); ax.set_ylabel('trọng số = 1/d² (đã chuẩn hóa)')
    ax.set_title(f'Kết quả: "?" ≈ {val:.3f}\n(giá trị thật {truth[target]:.3f})', fontsize=10)
    save(fig, 'v03_idw')


def iou():
    n = 40
    y, x = np.mgrid[0:n, 0:n]
    truth = (x - 18) ** 2 + (y - 20) ** 2 < 120
    pred = (x - 24) ** 2 + (y - 18) ** 2 < 110
    s = np.zeros((n, n)); s[truth & pred] = 2; s[~truth & pred] = 3; s[truth & ~pred] = 4; s[~truth & ~pred] = 1
    tp, fp, fn = (s == 2).sum(), (s == 3).sum(), (s == 4).sum()
    fig, axes = plt.subplots(1, 4, figsize=(15, 4))
    axes[0].imshow(truth, cmap=ListedColormap([GRAY, BLUE])); axes[0].set_title('Vùng cao THẬT')
    axes[1].imshow(pred, cmap=ListedColormap([GRAY, PURPLE])); axes[1].set_title('Vùng cao mô hình ĐOÁN')
    axes[2].imshow(s, cmap=ListedColormap([GRAY, BLUE, ORANGE, GREEN]), vmin=1, vmax=4)
    axes[2].set_title('Xanh = đoán đúng (giao)\ncam = báo nhầm, lục = bỏ sót')
    axes[3].axis('off')
    axes[3].text(0, 0.75, 'IoU = giao / hợp', fontsize=15, fontweight='bold')
    axes[3].text(0, 0.5, f'= xanh / (xanh + cam + lục)\n= {tp} / ({tp} + {fp} + {fn})\n= {tp / (tp + fp + fn):.2f}', fontsize=13)
    axes[3].text(0, 0.1, '1.0 = trùng khít hoàn toàn\n0.0 = không trùng chút nào', fontsize=11, color='#555')
    for a in axes[:3]: a.set_xticks([]); a.set_yticks([])
    save(fig, 'v04_iou')


def fill_vs_seg():
    x = np.linspace(0, 1, 200)
    truth = 0.30 + 0.32 * np.exp(-((x - 0.55) / 0.18) ** 2)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    ax = axes[0]
    ax.plot(x, truth, color='k', lw=2, label='AOD thật dọc một đường cắt')
    ax.axhline(T, color=RED, ls='--', label='ngưỡng 0.462')
    ax.fill_between(x, truth, T, where=truth >= T, color=BLUE, alpha=0.3, label='vùng "cao"')
    ax.set_title('"Lấp rồi lọc ngưỡng" học cả ĐỘ CAO của đường cong:\nbiết pixel nào sát ngưỡng, pixel nào xa ngưỡng'); ax.legend(fontsize=9, loc='lower center')
    ax.set_xlabel('vị trí'); ax.set_ylabel('AOD')
    ax = axes[1]
    ax.step(x, (truth >= T).astype(int), color=PURPLE, lw=2, where='mid')
    ax.set_yticks([0, 1], ['không cao (0)', 'cao (1)'])
    ax.set_title('"Phân vùng trực tiếp" chỉ thấy nhãn 0/1:\nmất thông tin "cách ngưỡng bao xa"'); ax.set_xlabel('vị trí')
    save(fig, 'v05_fill_vs_segment')


def unet():
    fig, ax = plt.subplots(figsize=(12, 4.6)); ax.axis('off'); ax.set_xlim(0, 12); ax.set_ylim(-0.9, 5.9)
    heights = [4, 3, 2, 1.2, 2, 3, 4]; xs = [1.5, 2.8, 4.1, 5.4, 6.7, 8.0, 9.3]
    labels = ['64×64\n32 kênh', '32×32\n64', '16×16\n128', '8×8\n256', '16×16\n128', '32×32\n64', '64×64\n32']
    cols = ['#9dc8f7', '#6aabf1', '#338ced', '#1757ac', '#338ced', '#6aabf1', '#9dc8f7']
    for x0, h, lab, c in zip(xs, heights, labels, cols):
        ax.add_patch(Rectangle((x0, 2.5 - h / 2), 0.7, h, fc=c, ec='k'))
        ax.text(x0 + 0.35, 2.5 - h / 2 - 0.35, lab, ha='center', va='top', fontsize=8.5)
    for a, b in ((0, 6), (1, 5), (2, 4)):
        y = 2.5 + heights[a] / 2 + 0.15
        ax.annotate('', xy=(xs[b] + 0.35, y), xytext=(xs[a] + 0.35, y), arrowprops=dict(arrowstyle='->', color=GREEN, lw=2, connectionstyle='arc3,rad=-0.2'))
    ax.text(5.75, 5.62, 'skip connection (cầu nối): mang chi tiết từ trái sang phải', color=GREEN, ha='center', fontsize=10)
    ax.text(0.1, 2.5, '5 ảnh\nđầu vào', fontsize=11, va='center')
    ax.annotate('', xy=(1.45, 2.5), xytext=(0.95, 2.5), arrowprops=dict(arrowstyle='->', lw=2))
    ax.text(1.5, -0.75, '← Encoder (thu nhỏ: nhìn bao quát)', fontsize=10)
    ax.text(6.4, -0.75, 'Decoder (phóng to lại: vẽ chi tiết) →', fontsize=10)
    ax.annotate('', xy=(10.6, 3.3), xytext=(10.05, 2.7), arrowprops=dict(arrowstyle='->', lw=2, color=YELLOW))
    ax.annotate('', xy=(10.6, 1.7), xytext=(10.05, 2.3), arrowprops=dict(arrowstyle='->', lw=2, color=PURPLE))
    ax.text(10.65, 3.3, 'đầu "lấp":\nđoán AOD', color='#9a6b00', fontsize=10, va='center')
    ax.text(10.65, 1.7, 'đầu "phân vùng":\nđoán P(cao)', color=PURPLE, fontsize=10, va='center')
    ax.set_title('U-Net: hình chữ U. Cùng một mạng, chỉ khác "đầu ra" (head)', pad=18)
    save(fig, 'v06_unet')


def bootstrap():
    days = rng.normal(0.006, 0.009, 28)
    means = np.array([rng.choice(days, 28).mean() for _ in range(2000)])
    lo, hi = np.percentile(means, [2.5, 97.5])
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
    axes[0].bar(range(28), days, color=[BLUE if d > 0 else ORANGE for d in days]); axes[0].axhline(0, color='k', lw=0.8)
    axes[0].set_title('Bước 1: hiệu số A − B của TỪNG NGÀY (28 ngày test)'); axes[0].set_xlabel('ngày'); axes[0].set_ylabel('IoU(A) − IoU(B)')
    axes[1].hist(means, bins=40, color='#9dc8f7'); axes[1].axvline(lo, color=RED, ls='--'); axes[1].axvline(hi, color=RED, ls='--')
    axes[1].axvline(0, color='k')
    axes[1].set_title(f'Bước 2: bốc lại 28 ngày (có lặp) 2.000 lần → 2.000 trung bình\nCI 95% = [{lo:+.3f}, {hi:+.3f}]')
    axes[1].set_xlabel('trung bình hiệu số')
    save(fig, 'v07_bootstrap')


def verdict():
    fig, ax = plt.subplots(figsize=(10, 3))
    rows = [('A tốt hơn B', 0.011, 0.006, 0.017, BLUE), ('Hòa (tie)', 0.006, -0.003, 0.013, '#888'), ('A kém hơn B', -0.006, -0.010, -0.003, ORANGE)]
    for k, (lab, m, lo, hi, c) in enumerate(rows):
        ax.errorbar(m, k, xerr=[[m - lo], [hi - m]], fmt='o', color=c, capsize=5, lw=2.5, ms=8)
        ax.text(0.021, k, lab, va='center', color=c, fontsize=12, fontweight='bold')
    ax.axvline(0, color='k'); ax.set_yticks([]); ax.set_xlim(-0.015, 0.03); ax.invert_yaxis()
    ax.set_xlabel('hiệu số IoU (A − B) và khoảng tin cậy 95%')
    ax.set_title('Luật kết luận: CI nằm hẳn bên phải 0 → tốt hơn; hẳn bên trái → kém hơn; chạm 0 → hòa')
    save(fig, 'v08_ket_luan_theo_cap')


def smoothing():
    x = np.linspace(0, 1, 200)
    truth = 0.30 + 0.32 * np.exp(-((x - 0.55) / 0.12) ** 2)
    pred = 0.30 + 0.16 * np.exp(-((x - 0.55) / 0.22) ** 2)
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(x, truth, 'k', lw=2, label='AOD thật'); ax.plot(x, pred, color=YELLOW, lw=2.5, label='U-Net đoán khi lỗ mây rất to (bị "làm phẳng")')
    ax.axhline(T, color=RED, ls='--', label='ngưỡng 0.462')
    ax.fill_between(x, truth, T, where=truth >= T, color=GREEN, alpha=0.3, label='vùng cao bị BỎ SÓT')
    ax.legend(fontsize=9); ax.set_xlabel('vị trí sâu trong lỗ mây'); ax.set_ylabel('AOD')
    ax.set_title('Khi không chắc, loss L1 kéo dự đoán về "mức giữa": sai số nhỏ, nhưng đỉnh cao bị cắt mất')
    save(fig, 'v09_lam_phang')


def protocol():
    fig, ax = plt.subplots(figsize=(13, 3.4)); ax.axis('off'); ax.set_xlim(0, 13); ax.set_ylim(0, 3)
    steps = [('15–16/12', 'Chốt ngưỡng 0.462,\nchia dữ liệu,\nluật kết luận', '#cce3fd'), ('16/12', 'Luật "dùng CAMS?"\n→ dùng', '#cce3fd'),
             ('17/12', 'Huấn luyện U-Net,\nchỉnh ngưỡng trên\nvalidation', '#d4f2e8'), ('18/12', 'Đóng băng:\nmã băm SHA-256\nmọi file', '#fde6c8'),
             ('19/12', 'Mở tập test\nĐÚNG 1 LẦN\n(có ghi nhật ký)', '#f9d0d0')]
    for k, (d, t, c) in enumerate(steps):
        x0 = 0.2 + k * 2.6
        ax.add_patch(Rectangle((x0, 0.6), 2.2, 1.7, fc=c, ec='k'))
        ax.text(x0 + 1.1, 2.5, d, ha='center', fontweight='bold'); ax.text(x0 + 1.1, 1.45, t, ha='center', va='center', fontsize=10)
        if k < 4: ax.annotate('', xy=(x0 + 2.55, 1.45), xytext=(x0 + 2.25, 1.45), arrowprops=dict(arrowstyle='->', lw=2))
    ax.set_title('Quy trình "chốt trước, kiểm tra sau": không ai sửa được luật sau khi đã thấy kết quả test')
    save(fig, 'v10_quy_trinh')


def notebook_images():
    nb = json.loads((ROOT / 'notebooks' / 'demo_end_to_end.ipynb').read_text())
    names = ['n01_mot_luot_bay', 'n02_tan_suat_nhin_thay', 'n03_phan_bo_aod', 'n04_tao_mot_ca', 'n05_baseline',
             'n06_dau_vao_unet', 'n07_dau_ra_unet', 'n08_cham_diem', 'n09_ket_qua_validation', 'n10_tan_suat_may', 'n11_ket_qua_test']
    imgs = [o['data']['image/png'] for c in nb['cells'] for o in c.get('outputs', []) if 'image/png' in o.get('data', {})]
    for name, img in zip(names, imgs):
        (OUT / f'{name}.png').write_bytes(base64.b64decode(img)); print('saved', name)


if __name__ == '__main__':
    pixels(); threshold(); idw(); iou(); fill_vs_seg(); unet(); bootstrap(); verdict(); smoothing(); protocol(); notebook_images()
