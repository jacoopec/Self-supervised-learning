import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

# -----------------------------
# 1. Hardcoded initial 2D embeddings
# -----------------------------
# We simulate 3 original samples: A, B, C.
# Each sample has 2 augmented views:
#
# A -> A_view1, A_view2
# B -> B_view1, B_view2
# C -> C_view1, C_view2
#
# In real SimCLR, these embeddings would come from:
# image -> augmentation -> encoder -> projection head
#
# Here, we optimize the 2D embeddings directly.

initial_embeddings = torch.tensor([
    [0.2,  0.1],   # A_view1
    [2.0,  1.0],   # A_view2

    [0.5,  2.5],   # B_view1
    [3.0,  3.0],   # B_view2

    [2.5, -1.0],   # C_view1
    [4.0,  0.5],   # C_view2
], dtype=torch.float32)

names = [
    "A1", "A2",
    "B1", "B2",
    "C1", "C2"
]

# Labels are only used for plotting.
# SimCLR itself does not use labels.
plot_labels = torch.tensor([0, 0, 1, 1, 2, 2])

# Make embeddings trainable
embeddings = torch.nn.Parameter(initial_embeddings.clone())

optimizer = torch.optim.Adam([embeddings], lr=0.05)


# -----------------------------
# 2. NT-Xent loss used in SimCLR
# -----------------------------
def simclr_nt_xent_loss(embeddings, temperature=0.2):
    """
    Minimal SimCLR loss.

    We assume the batch is ordered like this:

    index 0 = A_view1
    index 1 = A_view2

    index 2 = B_view1
    index 3 = B_view2

    index 4 = C_view1
    index 5 = C_view2

    Positive pairs:
    0 <-> 1
    2 <-> 3
    4 <-> 5

    Every other point is treated as a negative.
    """

    # Normalize embeddings
    z = F.normalize(embeddings, dim=1)

    # Cosine similarity matrix: [N, N]
    similarity_matrix = z @ z.T

    # Scale by temperature
    similarity_matrix = similarity_matrix / temperature

    N = embeddings.shape[0]

    # For each index, define its positive pair
    positive_index = torch.tensor([
        1, 0,   # A1 <-> A2
        3, 2,   # B1 <-> B2
        5, 4    # C1 <-> C2
    ])

    losses = []

    for i in range(N):
        # Similarity between anchor and its positive
        positive_sim = similarity_matrix[i, positive_index[i]]

        # All samples except itself are candidates
        mask = torch.arange(N) != i

        candidate_sims = similarity_matrix[i][mask]

        # NT-Xent loss:
        #
        # numerator = exp(sim(anchor, positive) / temperature)
        # denominator = sum exp(sim(anchor, all other samples) / temperature)
        #
        numerator = torch.exp(positive_sim)
        denominator = torch.exp(candidate_sims).sum()

        loss_i = -torch.log(numerator / denominator)

        losses.append(loss_i)

    return torch.stack(losses).mean()


# -----------------------------
# 3. Plot helper
# -----------------------------
def plot_embeddings(emb, title):
    emb = emb.detach()

    # SimCLR uses normalized embeddings for similarity,
    # so we plot normalized embeddings too.
    emb = F.normalize(emb, dim=1).numpy()

    plt.figure(figsize=(6, 5))

    plt.scatter(
        emb[:, 0],
        emb[:, 1],
        c=plot_labels.numpy(),
        s=150,
        cmap="tab10"
    )

    for i, name in enumerate(names):
        plt.text(
            emb[i, 0] + 0.03,
            emb[i, 1] + 0.03,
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
plot_embeddings(initial_embeddings, "Initial SimCLR 2D embeddings")


# -----------------------------
# 5. Training loop
# -----------------------------
epochs = 300

for epoch in range(epochs):
    optimizer.zero_grad()

    loss = simclr_nt_xent_loss(
        embeddings,
        temperature=0.2
    )

    loss.backward()
    optimizer.step()

    if epoch % 50 == 0:
        print(f"Epoch {epoch:03d} | Loss: {loss.item():.4f}")


# -----------------------------
# 6. Show final situation
# -----------------------------
plot_embeddings(embeddings, "Final embeddings after SimCLR training")


# -----------------------------
# 7. Print final normalized coordinates
# -----------------------------
final_embeddings = F.normalize(embeddings.detach(), dim=1)

print("\nFinal normalized embeddings:")
for name, point in zip(names, final_embeddings):
    print(f"{name} | x={point[0]:.3f}, y={point[1]:.3f}")