import os
from torchvision.datasets import MNIST
from torchvision import transforms

# Folder where MNIST will be downloaded
download_folder = "mnist_data"

# Folder where PNG images will be saved
output_folder = "mnist_raw_images"

# Download MNIST training set
mnist_train = MNIST(
    root=download_folder,
    train=True,
    download=True
)

# Download MNIST test set
mnist_test = MNIST(
    root=download_folder,
    train=False,
    download=True
)

def save_mnist_images(dataset, split_name):
    for idx, (image, label) in enumerate(dataset):
        label_folder = os.path.join(output_folder, split_name, str(label))
        os.makedirs(label_folder, exist_ok=True)

        image_path = os.path.join(label_folder, f"{idx}.png")
        image.save(image_path)

save_mnist_images(mnist_train, "train")
save_mnist_images(mnist_test, "test")

print("MNIST images saved as PNG files.")