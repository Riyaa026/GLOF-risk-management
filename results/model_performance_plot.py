import matplotlib.pyplot as plt
import numpy as np

# Metrics for two scenarios: Standard and Monsoon Robustness
metrics = ['IoU', 'F1', 'Precision', 'Recall', 'Accuracy', 'Kappa']
standard_scores = [0.876, 0.934, 0.941, 0.927, 0.962, 0.891]
monsoon_scores = [0.831, 0.907, 0.919, 0.895, 0.948, 0.854]

x = np.arange(len(metrics))
width = 0.35

fig, ax = plt.subplots(figsize=(9, 5))
rects1 = ax.bar(x - width/2, standard_scores, width, label='Standard')
rects2 = ax.bar(x + width/2, monsoon_scores, width, label='Monsoon Robustness')

ax.set_ylabel('Score')
ax.set_ylim(0.8, 1.0)
ax.set_title('Model Performance Metrics: Standard vs Monsoon Robustness')
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.legend()

for rects in [rects1, rects2]:
    for rect in rects:
        height = rect.get_height()
        ax.annotate(f'{height:.3f}',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=8)

plt.tight_layout()
plt.savefig('results/model_performance_comparison.png', dpi=200)
plt.show()
