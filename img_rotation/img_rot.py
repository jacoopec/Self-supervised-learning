import os
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split

import torchvision.transforms as transforms
import matplotlib.pyplot as plt


# ----------------------------------------------------
# 1. Configuration
# ----------------------------------------------------

IMAGE_FOLDER  = "."   # folder containing your 4 images
IMAGE_SIZE    = 32           # low resolution: 32x32
BATCH_SIZE    = 1
EPOCHS        = 100
LEARNING_RATE = 0.01


# ----------------------------------------------------
# 2. Manually assign labels
# ----------------------------------------------------

# Change these filenames to match your real images
image_label_map = {
    "0.png": 0,
    "90.png": 1,
    "180.png": 2,
    "270.png": 3,
}

label_names = {
    0: "0°",
    1: "90°",
    2: "180°",
    3: "270°",
}


# ----------------------------------------------------
# 3. Custom Dataset
# ----------------------------------------------------

class FourImagesDataset(Dataset):
    def __init__(self, image_folder, image_label_map, transform=None):
        self.image_folder = image_folder
        self.image_label_map = image_label_map
        self.transform = transform

        self.image_files = list(image_label_map.keys())

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, index):
        image_name = self.image_files[index]
        image_path = os.path.join(self.image_folder, image_name)

        image = Image.open(image_path).convert("RGB")
        label = self.image_label_map[image_name]

        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.long)


# ----------------------------------------------------
# 4. Image transformations
# ----------------------------------------------------

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
])


dataset = FourImagesDataset(
    image_folder    = IMAGE_FOLDER,
    image_label_map = image_label_map,
    transform       = transform
)


# ----------------------------------------------------
# 5. Train/test split
# ----------------------------------------------------

# With only 4 images, this is just for demonstration.
# 3 images for training, 1 for testing.
train_size = 3
test_size = 1

# train_dataset, test_dataset = random_split(
#     dataset,
#     [train_size, test_size],
#     generator=torch.Generator().manual_seed(42)
# )

train_loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

# test_loader = DataLoader(
#     test_dataset,
#     batch_size=1,
#     shuffle=False
# )


# ----------------------------------------------------
# 6. Define a small CNN
# ----------------------------------------------------

class SmallCNN(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()

        self.features = nn.Sequential(
            # Input: [B, 3, 32, 32]

            nn.Conv2d( in_channels=3, out_channels=16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            # [B, 16, 16, 16]

            nn.Conv2d( in_channels=16, out_channels=32, kernel_size=3, padding=1 ),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            # [B, 32, 8, 8]
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 8 * 8, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


model = SmallCNN(num_classes=4)


# ----------------------------------------------------
# 7. Loss and optimizer
# ----------------------------------------------------

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)


# ----------------------------------------------------
# 8. Training loop
# ----------------------------------------------------

loss_history = []

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0.0

    for images, labels in train_loader:
        predictions = model(images)

        loss = criterion(predictions, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / len(train_loader)
    loss_history.append(average_loss)

    if (epoch + 1) % 10 == 0:
        print(f"Epoch [{epoch + 1}/{EPOCHS}], Loss: {average_loss:.4f}")


# ----------------------------------------------------
# 9. Plot loss
# ----------------------------------------------------

plt.figure(figsize=(8, 5))
plt.plot(loss_history)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training Loss")
plt.grid(True)
plt.show()


# ----------------------------------------------------
# 10. Testing
# ----------------------------------------------------

model.eval()

correct = 0
total = 0

print("\nTesting results:")

with torch.no_grad():
    for images, labels in train_loader:
        outputs = model(images)

        predicted_class = torch.argmax(outputs, dim=1)

        true_label = labels.item()
        predicted_label = predicted_class.item()

        print(f"True label: {label_names[true_label]}")
        print(f"Predicted label: {label_names[predicted_label]}")
        print("-" * 30)

        if predicted_label == true_label:
            correct += 1

        total += 1

accuracy = correct / total

print(f"Test accuracy: {accuracy * 100:.2f}%")