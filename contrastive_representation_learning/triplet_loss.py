import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# -----------------------------
# 1. Hardcoded initial 2D embeddings
# -----------------------------
initial_embeddings = torch.tensor([
    [0.0,  0.0],   # A1
    [2.0,  1.0],   # A2

    [0.5,  2.5],   # B1
    [3.0,  3.0],   # B2

    [2.5, -1.0],   # C1
    [4.0,  0.5],   # C2
], dtype=torch.float32)

labels = torch.tensor([0, 0, 1, 1, 2, 2])
names = ["A1", "A2", "B1", "B2", "C1", "C2"]

# Make embeddings trainable
embeddings = torch.nn.Parameter(initial_embeddings.clone())

optimizer = torch.optim.Adam([embeddings], lr=0.05)

# PyTorch triplet loss
triplet_loss_fn = nn.TripletMarginLoss(
    margin=1.0,
    p=2
)


# -----------------------------
# 2. Define triplets manually
# -----------------------------
# Format:
# anchor index, positive index, negative index

triplets = [
    # Anchor A1, positive A2, negatives from B/C
    (0, 1, 2),
    (0, 1, 4),

    # Anchor A2, positive A1, negatives from B/C
    (1, 0, 3),
    (1, 0, 5),

    # Anchor B1, positive B2, negatives from A/C
    (2, 3, 0),
    (2, 3, 4),

    # Anchor B2, positive B1, negatives from A/C
    (3, 2, 1),
    (3, 2, 5),

    # Anchor C1, positive C2, negatives from A/B
    (4, 5, 0),
    (4, 5, 2),

    # Anchor C2, positive C1, negatives from A/B
    (5, 4, 1),
    (5, 4, 3),
]


# -----------------------------
# 3. Plot helper
# -----------------------------
def plot_embeddings(emb, title):
    emb = emb.detach().numpy()

    plt.figure(figsize=(6, 5))

    plt.scatter(
        emb[:, 0],
        emb[:, 1],
        c=labels.numpy(),
        s=150,
        cmap="tab10"
    )

    for i, name in enumerate(names):
        plt.text(
            emb[i, 0] + 0.05,
            emb[i, 1] + 0.05,
            name,
            fontsize=12
        )

    plt.title(title)
    plt.xlabel("Embedding dimension 1")
    plt.ylabel("Embedding dimension 2")
    plt.grid(True)
    plt.axis("equal")
    plt.show()


# -----------------------------
# 4. Show initial situation
# -----------------------------
plot_embeddings(initial_embeddings, "Initial 2D embeddings")


# -----------------------------
# 5. Training loop
# -----------------------------
epochs = 300

for epoch in range(epochs):
    optimizer.zero_grad()

    total_loss = 0

    for anchor_idx, positive_idx, negative_idx in triplets:
        anchor = embeddings[anchor_idx].unsqueeze(0)
        positive = embeddings[positive_idx].unsqueeze(0)
        negative = embeddings[negative_idx].unsqueeze(0)

        loss = triplet_loss_fn(anchor, positive, negative)
        total_loss += loss

    total_loss = total_loss / len(triplets)

    total_loss.backward()
    optimizer.step()

    if epoch % 50 == 0:
        print(f"Epoch {epoch:03d} | Loss: {total_loss.item():.4f}")


# -----------------------------
# 6. Show final result
# -----------------------------
plot_embeddings(embeddings, "Final embeddings after Triplet Loss training")


# -----------------------------
# 7. Print final coordinates
# -----------------------------
print("\nFinal embeddings:")
for name, point, label in zip(names, embeddings.detach(), labels):
    print(f"{name} | class={label.item()} | x={point[0]:.3f}, y={point[1]:.3f}")