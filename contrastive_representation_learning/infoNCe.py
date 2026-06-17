import torch
import torch.nn.functional as F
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


# -----------------------------
# 2. InfoNCE loss
# -----------------------------
def info_nce_loss(embeddings, labels, temperature=0.2):
    """
    Minimal supervised InfoNCE loss.

    For each anchor:
    - positives are points with the same label
    - negatives are points with different labels

    The loss pushes the anchor close to positives
    and far from negatives.
    """

    # Normalize embeddings so dot product becomes cosine similarity
    z = F.normalize(embeddings, dim=1)

    # Similarity matrix: [N, N]
    similarity_matrix = z @ z.T

    # Scale similarities by temperature
    similarity_matrix = similarity_matrix / temperature

    N = embeddings.shape[0]
    losses = []

    for i in range(N):
        # Do not compare the point with itself
        not_self = torch.arange(N) != i

        # Positive mask: same class, but not itself
        positive_mask = (labels == labels[i]) & not_self

        # Candidate mask: all points except itself
        candidate_mask = not_self

        # Similarity between anchor and positives
        positive_similarities = similarity_matrix[i][positive_mask]

        # Similarity between anchor and all other points
        candidate_similarities = similarity_matrix[i][candidate_mask]

        # InfoNCE:
        #
        # numerator   = exp(sim(anchor, positive))
        # denominator = exp(sim(anchor, positive)) + exp(sim(anchor, negatives))
        #
        numerator = torch.exp(positive_similarities).sum()
        denominator = torch.exp(candidate_similarities).sum()

        loss_i = -torch.log(numerator / denominator)

        losses.append(loss_i)

    return torch.stack(losses).mean()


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
# 4. Show initial embeddings
# -----------------------------
plot_embeddings(initial_embeddings, "Initial 2D embeddings")


# -----------------------------
# 5. Training loop
# -----------------------------
epochs = 300

for epoch in range(epochs):
    optimizer.zero_grad()

    loss = info_nce_loss(
        embeddings,
        labels,
        temperature=0.2
    )

    loss.backward()
    optimizer.step()

    if epoch % 50 == 0:
        print(f"Epoch {epoch:03d} | Loss: {loss.item():.4f}")


# -----------------------------
# 6. Show final embeddings
# -----------------------------
plot_embeddings(embeddings, "Final embeddings after InfoNCE training")


# -----------------------------
# 7. Print final coordinates
# -----------------------------
print("\nFinal embeddings:")
for name, point, label in zip(names, embeddings.detach(), labels):
    print(
        f"{name} | class={label.item()} | "
        f"x={point[0]:.3f}, y={point[1]:.3f}"
    )