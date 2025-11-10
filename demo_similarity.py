"""Similarity matching - 30 minutes. Creates chart + numbers"""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load embeddings
data = np.load("results/embeddings.npz")
embeddings = data['embeddings']
names = data['names']

print(f"Computing similarity for {len(embeddings)} embeddings...")

# Similarity matrix
n = len(embeddings)
sim_matrix = np.zeros((n, n))

for i in range(n):
    for j in range(n):
        sim_matrix[i, j] = np.dot(embeddings[i], embeddings[j])

# Print results
print("\nSimilarity Matrix:")
for i in range(n):
    print(f"{names[i]:20}", end="")
    for j in range(n):
        print(f"{sim_matrix[i, j]:7.3f}", end="")
    print()

# Analyze
same_person = []
different_person = []

for i in range(n):
    for j in range(i+1, n):
        sim = sim_matrix[i, j]
        # Guess same/different by filename
        if names[i].split('_')[0] == names[j].split('_')[0]:
            same_person.append(sim)
        else:
            different_person.append(sim)

# Stats
if same_person:
    avg_same = np.mean(same_person)
    print(f"\nSame person avg: {avg_same:.3f}")
else:
    avg_same = 0

if different_person:
    avg_diff = np.mean(different_person)
    print(f"Different person avg: {avg_diff:.3f}")
else:
    avg_diff = 0

# Accuracy
threshold = 0.70
if same_person and different_person:
    correct_same = sum(1 for s in same_person if s >= threshold)
    correct_diff = sum(1 for s in different_person if s < threshold)
    accuracy = (correct_same + correct_diff) / (len(same_person) + len(different_person)) * 100
    print(f"Accuracy: {accuracy:.1f}%")
else:
    accuracy = 0

# Visualize
plt.figure(figsize=(8, 6))
sns.heatmap(sim_matrix, annot=True, fmt='.2f', cmap='RdYlGn',
            xticklabels=[n.split('.')[0][:8] for n in names],
            yticklabels=[n.split('.')[0][:8] for n in names],
            vmin=0, vmax=1)
plt.title('Similarity Matrix (Green=Match, Red=Different)', fontweight='bold')
plt.tight_layout()
plt.savefig("results/similarity_matrix.png", dpi=200)
print("✓ Chart saved: results/similarity_matrix.png")

# Save stats
with open("results/similarity_stats.txt", 'w') as f:
    f.write(f"Same person avg: {avg_same:.3f}\n")
    f.write(f"Different person avg: {avg_diff:.3f}\n")
    f.write(f"Threshold: {threshold}\n")
    f.write(f"Accuracy: {accuracy:.1f}%\n")

print(f"\n✅ Done! Check results/ folder")
print("\nFor presentation:")
print(f"- Same person similarity: {avg_same:.2f}")
print(f"- Different person: {avg_diff:.2f}")
print(f"- Accuracy: {accuracy:.0f}%")