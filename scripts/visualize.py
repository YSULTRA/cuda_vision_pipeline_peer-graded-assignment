# Copyright 2024 CUDA Vision Pipeline
# Generates timing and quality charts from metrics.csv.
import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

CSV = 'data/logs/metrics.csv'
OUT = 'data/logs'

if not os.path.exists(CSV):
    print("metrics.csv not found — run the pipeline first")
    raise SystemExit

df = pd.read_csv(CSV)
print(f"Loaded {len(df)} rows from metrics.csv")
print(df[['mean', 'stddev', 'entropy', 'psnr_db', 't_total_ms']].describe().round(3))

# Timing stacked bar.
fig, ax = plt.subplots(figsize=(14, 4))
sub  = df.head(200)
idx  = np.arange(len(sub))
cols = ['t_norm_ms','t_denoise_ms','t_up_ms','t_super_ms','t_sharp_ms']
lbls = ['Normalize','Denoise','Upsample','SuperRes','EdgeSharpen']
clrs = ['#4E79A7','#F28E2B','#E15759','#76B7B2','#59A14F']
bot  = np.zeros(len(sub))
for col, lbl, clr in zip(cols, lbls, clrs):
    v = sub[col].fillna(0).values
    ax.bar(idx, v, bottom=bot, color=clr, label=lbl, width=0.9)
    bot += v
ax.set_xlabel('Image Index')
ax.set_ylabel('GPU Time (ms)')
ax.set_title('Per-Image GPU Stage Timing (first 200 images)')
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(f'{OUT}/timing.png', dpi=150)
plt.show()

# Quality histograms.
fig, axes = plt.subplots(1, 4, figsize=(18, 4))
metrics = [
    ('mean',    'Mean Pixel Value', '#4E79A7'),
    ('stddev',  'Std Dev',          '#F28E2B'),
    ('psnr_db', 'PSNR (dB)',        '#59A14F'),
    ('entropy', 'Entropy (bits)',   '#B07AA1'),
]
for ax, (col, title, clr) in zip(axes, metrics):
    ax.hist(df[col].dropna(), bins=40, color=clr, edgecolor='white')
    ax.axvline(df[col].mean(), color='red', lw=1.5,
               label=f'mean={df[col].mean():.2f}')
    ax.set_title(title)
    ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(f'{OUT}/quality.png', dpi=150)
plt.show()

throughput = 1000.0 / df['t_total_ms'].mean()
print(f"\nThroughput : {throughput:.1f} img/s")
print(f"Mean PSNR  : {df['psnr_db'].mean():.2f} dB")
print(f"Mean Entropy: {df['entropy'].mean():.2f} bits")
