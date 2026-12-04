import csv, json, pathlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

lab3 = pathlib.Path('lab3_neural_cv')
fig_dir = lab3 / 'output' / 'figures'
fig_dir.mkdir(parents=True, exist_ok=True)

metrics = list(csv.DictReader(open(lab3 / 'output' / 'metrics.csv')))
hist = json.loads((lab3 / 'output' / 'history.json').read_text(encoding='utf-8'))
pf = json.loads((lab3 / 'output' / 'pov_per_frame.json').read_text(encoding='utf-8'))

# Also read Lab 1 per-frame IoU for exact comparison badges
lab1_pf = {}
for r in csv.DictReader(open('output/metrics.csv')):
    if r['method'] == 'M3b_SLIC_RG_Post':
        lab1_pf[r['frame']] = float(r['iou'])

# ----------------------------------------------------------------------------
# Figure 1: 5-Column Visual Comparison (Original | GT | Lab1 SLIC | Z2 Zero-Shot | A3 Adapted SegFormer)
# ----------------------------------------------------------------------------
pov_sel = [
    ('frame_038', 'frame_038 (Lab1 Fail -> Fixed!)', 'dev'),
    ('frame_043', 'frame_043 (Test, A-pillar)', 'test'),
    ('frame_049', 'frame_049 (Test, curve)', 'test'),
    ('frame_052', 'frame_052 (Test, guardrail)', 'test'),
]
cols = ['Original', 'Ground Truth', 'Lab 1: C++ SLIC+RAG', 'Z2: SegFormer Zero-Shot', 'A3: SegFormer Adapted']
tw, th = 320, 160
pad_x, pad_y, hdr_h = 8, 8, 34
W = len(cols) * tw + (len(cols) + 1) * pad_x
H = hdr_h + len(pov_sel) * (th + pad_y) + pad_y

grid = Image.new('RGB', (W, H), (255, 255, 255))
draw = ImageDraw.Draw(grid)
for ci, title in enumerate(cols):
    x = pad_x + ci * (tw + pad_x)
    draw.rectangle([x, 4, x + tw, hdr_h - 4], fill=(30, 41, 59))
    draw.text((x + 10, 10), title, fill=(255, 255, 255))

for ri, (stem, row_lbl, sp) in enumerate(pov_sel):
    y = hdr_h + ri * (th + pad_y)
    fname = f'{stem}.png'
    orig = Image.open(f'frames/{fname}').convert('RGB')
    gt_m = Image.open(f'masks_gt/{fname}').convert('L')
    gt_ov = orig.copy()
    gt_tint = Image.new('RGB', orig.size, (230, 50, 50))
    gt_ov.paste(Image.blend(orig, gt_tint, 0.45), (0, 0), gt_m)

    lab1_im = Image.open(f'output/{stem}_m3b_overlay.png').convert('RGB')
    if sp == 'dev':
        z2_im = Image.open(lab3 / 'output' / 'pov_overlays' / 'z2_segformer_zeroshot_dev' / fname).convert('RGB')
        a3_im = Image.open(lab3 / 'output' / 'pov_overlays' / 'a3_segformer_adapted_dev' / fname).convert('RGB')
        z2_iou = pf['frame_038_val']['Z2_SegFormer_ZeroShot']
        a3_iou = pf['frame_038_val']['A3_SegFormer_Adapted']
    else:
        z2_im = Image.open(lab3 / 'output' / 'pov_overlays' / 'z2_segformer_zeroshot' / fname).convert('RGB')
        a3_im = Image.open(lab3 / 'output' / 'pov_overlays' / 'a3_segformer_adapted' / fname).convert('RGB')
        z2_iou = pf['z2_test'][fname]['iou']
        a3_iou = pf['a3_test'][fname]['iou']

    l1_iou = lab1_pf[fname]
    imgs = [orig, gt_ov, lab1_im, z2_im, a3_im]
    badges = [row_lbl, 'GT Mask', f'IoU: {l1_iou:.3f}', f'IoU: {z2_iou:.3f}', f'IoU: {a3_iou:.3f}']
    for ci, (im, b) in enumerate(zip(imgs, badges)):
        x = pad_x + ci * (tw + pad_x)
        grid.paste(im.resize((tw, th), Image.Resampling.LANCZOS), (x, y))
        bw = 210 if ci == 0 else 105
        draw.rectangle([x + 4, y + 4, x + bw, y + 22], fill=(0, 0, 0))
        draw.text((x + 8, y + 6), b, fill=(255, 255, 100))

grid.save(fig_dir / 'fig1_visual_domain_adaptation.png')
print('Saved fig1_visual_domain_adaptation.png')

# ----------------------------------------------------------------------------
# Figure 2: Stage 1 CamVid Ablation + Stage 2/3 Cross-Domain & Lab 1 Comparison
# ----------------------------------------------------------------------------
by_exp = {r['experiment']: r for r in metrics}
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7), dpi=200, gridspec_kw={'width_ratios': [1.0, 1.35]})

# Panel 1: Stage 1 CamVid Test (233 frames)
s1_keys = ['E1_ResUNet_BCE_NoAug', 'E2_ResAttnUNet_BCE_NoAug', 'E3_ResAttnUNet_BCEDice_Aug', 'E4_SegFormerB0_BCEDice_Aug']
s1_lbls = ['E1: ResUNet\nBCE, NoAug', 'E2: +Attn\n+ASPP', 'E3: +Dice\n+TrainAug', 'E4: SegFormer\n-B0 (ViT)']
s1_iou = [float(by_exp[k]['mIoU']) for k in s1_keys]
s1_dice = [float(by_exp[k]['mDice']) for k in s1_keys]

x1 = np.arange(len(s1_lbls))
w = 0.34
b1 = ax1.bar(x1 - w/2, s1_iou, w, label='CamVid Test mIoU', color='#3b82f6')
b2 = ax1.bar(x1 + w/2, s1_dice, w, label='CamVid Test mDice', color='#8b5cf6')
ax1.set_ylim(0.75, 1.02)
ax1.set_ylabel('Метрика якості')
ax1.set_title('Stage 1: Абляція на CamVid Test (233 кадри)')
ax1.set_xticks(x1); ax1.set_xticklabels(s1_lbls, fontsize=8.5)
ax1.grid(axis='y', linestyle='--', alpha=0.4)
ax1.legend(fontsize=8.5, loc='lower right')
for bars in (b1, b2):
    for bar in bars:
        hv = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2, hv + 0.005, f'{hv:.3f}', ha='center', va='bottom', fontsize=7.5)

# Panel 2: Target Domain Mountain-POV-Road-43 Held-out Test (13 frames, native 640x320)
s2_lbls = ['Z1: CNN\nZero-Shot', 'Z2: ViT\nZero-Shot', 'Lab 1:\nC++ SLIC', 'A2: ViT\nFrozenEnc', 'A1: CNN\nAdapted', 'A3: ViT\nFull FT']
s2_iou = [
    float(by_exp['Z1_ResAttnUNet_ZeroShot']['mIoU']),
    float(by_exp['Z2_SegFormerB0_ZeroShot']['mIoU']),
    0.8621,
    float(by_exp['A2_SegFormerB0_POV_FrozenEnc']['mIoU']),
    float(by_exp['A1_ResAttnUNet_POV_Adapted']['mIoU']),
    float(by_exp['A3_SegFormerB0_POV_FullFT']['mIoU']),
]
s2_colors = ['#f97316', '#f59e0b', '#64748b', '#a855f7', '#06b6d4', '#10b981']
x2 = np.arange(len(s2_lbls))
bars2 = ax2.bar(x2, s2_iou, 0.56, color=s2_colors)
ax2.axhline(0.8621, color='#475569', ls='--', lw=1.2, alpha=0.8, label='Бейзлайн Лаби 1 (C++ SLIC = 0.862)')
ax2.set_ylim(0.0, 1.06)
ax2.set_ylabel('Held-out POV Test mIoU (640×320)')
ax2.set_title('Stage 2–3: Доменна адаптація на POV Test (13 кадрів)')
ax2.set_xticks(x2); ax2.set_xticklabels(s2_lbls, fontsize=8.5)
ax2.grid(axis='y', linestyle='--', alpha=0.4)
ax2.legend(fontsize=8.5, loc='upper left')
for bar in bars2:
    hv = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2, hv + 0.018, f'{hv:.3f}', ha='center', va='bottom', fontsize=8, fontweight='bold')

plt.tight_layout()
plt.savefig(fig_dir / 'fig2_benchmark_comparison.png', dpi=200)
plt.close()
print('Saved fig2_benchmark_comparison.png')

# ----------------------------------------------------------------------------
# Figure 3: Learning Curves (Stage 1 SegFormer on CamVid + Stage 3 Few-Shot POV Adaptation)
# ----------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=200)

ep_cam = np.arange(1, len(hist['E4_SegFormerB0_BCEDice_Aug']['val_mIoU']) + 1)
ax1.plot(ep_cam, hist['E4_SegFormerB0_BCEDice_Aug']['val_mIoU'], 'o-', lw=2.0, color='#10b981', label='Val mIoU (SegFormer-B0)')
ax1.plot(ep_cam, hist['E4_SegFormerB0_BCEDice_Aug']['val_mDice'], 's--', lw=1.5, color='#3b82f6', label='Val mDice (SegFormer-B0)')
ax1.set_title('Stage 1: Навчання SegFormer-B0 на CamVid (20 епох)')
ax1.set_xlabel('Епоха'); ax1.set_ylabel('Метрика на CamVid Val')
ax1.set_ylim(0.84, 1.0)
ax1.grid(True, linestyle='--', alpha=0.4)
ax1_r = ax1.twinx()
ax1_r.plot(ep_cam, hist['E4_SegFormerB0_BCEDice_Aug']['train_loss'], '^:', lw=1.4, color='#ef4444', label='Train Loss (BCE+Dice)')
ax1_r.set_ylabel('Train Loss', color='#ef4444'); ax1_r.tick_params(axis='y', labelcolor='#ef4444')
l1, lb1 = ax1.get_legend_handles_labels()
l2, lb2 = ax1_r.get_legend_handles_labels()
ax1.legend(l1 + l2, lb1 + lb2, fontsize=8, loc='center right')

ep_pov = np.arange(1, len(hist['A3_SegFormerB0_POV_FullFT']['val_mIoU']) + 1)
ax2.plot(ep_pov, hist['A3_SegFormerB0_POV_FullFT']['val_mIoU'], 'o-', lw=2.2, color='#10b981', label='A3: SegFormer Full FT (best 0.924)')
ax2.plot(ep_pov, hist['A1_ResAttnUNet_POV_Adapted']['val_mIoU'], 's-', lw=1.9, color='#06b6d4', label='A1: ResAttnUNet CNN (best 0.909)')
ax2.plot(ep_pov, hist['A2_SegFormerB0_POV_FrozenEnc']['val_mIoU'], '^--', lw=1.7, color='#a855f7', label='A2: SegFormer Frozen Enc (best 0.854)')
ax2.set_title('Stage 3: Few-Shot адаптація (POV Val, 25 епох)')
ax2.set_xlabel('Епоха'); ax2.set_ylabel('POV Val mIoU')
ax2.set_ylim(0.55, 0.96)
ax2.grid(True, linestyle='--', alpha=0.4)
ax2.legend(fontsize=8.2, loc='lower right')

plt.tight_layout()
plt.savefig(fig_dir / 'fig3_learning_curves.png', dpi=200)
plt.close()
print('Saved fig3_learning_curves.png')
