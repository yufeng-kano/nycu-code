import csv
import statistics

import matplotlib.pyplot as plt

with open('latency.csv') as f:
    ms = [float(row['latency_ms']) for row in csv.DictReader(f)]
mean = statistics.mean(ms)
std = statistics.stdev(ms)
print(f'n={len(ms)}  mean={mean:.2f} ms  std={std:.2f} ms  CV={std / mean:.4f}'
      f'  median={statistics.median(ms):.1f}  min={min(ms):.1f}  max={max(ms):.1f}')

fig, (ax_hist, ax_time) = plt.subplots(1, 2, figsize=(12, 4.5))
ax_hist.hist(ms, bins=30, color='#4C78A8', edgecolor='white')
ax_hist.axvline(mean, color='black', linestyle='--', linewidth=1)
ax_hist.set_title(f'End-to-end latency (n={len(ms)}, mean={mean:.1f} ms, CV={std / mean:.3f})')
ax_hist.set_xlabel('Latency (ms)')
ax_hist.set_ylabel('Count')
ax_time.plot(range(1, len(ms) + 1), ms, marker='.', color='#4C78A8', linewidth=1)
ax_time.set_title('Latency per sample (sent every 500 ms)')
ax_time.set_xlabel('Sample #')
ax_time.set_ylabel('Latency (ms)')
fig.tight_layout()
fig.savefig('latency_plot.png', dpi=150)
print('saved latency_plot.png')
