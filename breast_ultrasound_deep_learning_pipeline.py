
# Breast Ultrasound Deep Learning Pipeline
# Step 1–3: Image preprocessing + Image–Mask pairing


# -------------------------
# STEP 0: Import libraries
# -------------------------

import os                         # For file and folder handling
from PIL import Image             # For loading images
import torch                      # Deep learning framework
from torchvision import transforms  # Image transformations


# ------------------------------------------------
# STEP 1: Define preprocessing transformations
# ------------------------------------------------
# What this does:
# 1. Convert RGB → Grayscale (ultrasound has no color)
# 2. Resize all images to same size (224 × 224)
# 3. Convert image pixels to tensors (numbers)
# 4. Normalize values so training is stable

preprocess_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),   # RGB → Grayscale
    transforms.Resize((224, 224)),                  # Fixed image size
    transforms.ToTensor(),                          # Convert to tensor
    transforms.Normalize(mean=[0.5], std=[0.5])     # Normalize
])


# ------------------------------------------------
# STEP 2: Define dataset root directory
# ------------------------------------------------
# This folder contains:
# - caseXXX.png        → ultrasound image
# - caseXXX_tumor.png  → tumor mask

IMAGE_ROOT = "BrEaST-Lesions_USG-images_and_masks"


# ------------------------------------------------
# STEP 3: Pair each image with its tumor mask
# ------------------------------------------------
# Why this matters:
# The model must see BOTH:
# - the ultrasound image
# - the correct tumor location (mask)

def get_image_mask_pairs(root_dir):
    """
    This function scans the dataset folder and
    returns a list of (image_path, mask_path) pairs.
    """
    pairs = []

    for file in os.listdir(root_dir):
        # Select only ultrasound images (not tumor masks)
        if file.endswith(".png") and "_tumor" not in file:
            image_path = os.path.join(root_dir, file)

            # Corresponding tumor mask name
            mask_name = file.replace(".png", "_tumor.png")
            mask_path = os.path.join(root_dir, mask_name)

            # Only keep the pair if mask exists
            if os.path.exists(mask_path):
                pairs.append((image_path, mask_path))

    return pairs


# ------------------------------------------------
# STEP 4: Test the pipeline with one sample
# ------------------------------------------------

pairs = get_image_mask_pairs(IMAGE_ROOT)

print("Total image-mask pairs found:", len(pairs))

# Take the first image-mask pair for testing
image_path, mask_path = pairs[0]

print("Testing image:", image_path)
print("Testing mask :", mask_path)

# Load the ultrasound image (RGB → then grayscale via transform)
image = Image.open(image_path).convert("RGB")

# Load the tumor mask (already grayscale)
mask = Image.open(mask_path).convert("L")

# Apply preprocessing
image_tensor = preprocess_transform(image)
mask_tensor = preprocess_transform(mask)

# Print shapes to confirm correctness
print("Processed image shape:", image_tensor.shape)
print("Processed mask shape :", mask_tensor.shape)


# ============================================================
# STEP 4: Create PyTorch Dataset + Train/Val/Test Split
# ============================================================

from torch.utils.data import Dataset, DataLoader, random_split


# ------------------------------------------------
# Custom Dataset Class
# ------------------------------------------------
class BreastUltrasoundDataset(Dataset):
    """
    Custom Dataset for Breast Ultrasound images and tumor masks
    """

    def __init__(self, image_mask_pairs, transform=None):
        self.image_mask_pairs = image_mask_pairs
        self.transform = transform

    def __len__(self):
        # Total number of image-mask pairs
        return len(self.image_mask_pairs)

    def __getitem__(self, idx):
        image_path, mask_path = self.image_mask_pairs[idx]

        # Load image and mask
        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        # Apply preprocessing if provided
        if self.transform:
            image = self.transform(image)
            mask = self.transform(mask)

        return image, mask


# ------------------------------------------------
# Create Dataset object
# ------------------------------------------------
full_dataset = BreastUltrasoundDataset(
    image_mask_pairs=pairs,
    transform=preprocess_transform
)

print("Total dataset size:", len(full_dataset))


# ------------------------------------------------
# Train / Validation / Test Split
# ------------------------------------------------
train_size = int(0.7 * len(full_dataset))
val_size   = int(0.15 * len(full_dataset))
test_size  = len(full_dataset) - train_size - val_size

train_dataset, val_dataset, test_dataset = random_split(
    full_dataset,
    [train_size, val_size, test_size]
)

print("Train size:", len(train_dataset))
print("Validation size:", len(val_dataset))
print("Test size:", len(test_dataset))


# ------------------------------------------------
# Create DataLoaders (for training later)
# ------------------------------------------------
train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
val_loader   = DataLoader(val_dataset, batch_size=8, shuffle=False)
test_loader  = DataLoader(test_dataset, batch_size=8, shuffle=False)


# ------------------------------------------------
# Test DataLoader
# ------------------------------------------------
sample_images, sample_masks = next(iter(train_loader))

print("Batch image shape:", sample_images.shape)
print("Batch mask shape :", sample_masks.shape)


# ============================================================
# STEP 5: Define U-Net Model (Medical Segmentation)
# ============================================================

import torch.nn as nn
import torch.nn.functional as F


# -------------------------
# U-Net building blocks
# -------------------------

class DoubleConv(nn.Module):
    """
    Two convolution layers with ReLU
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    def __init__(self):
        super().__init__()

        # Encoder
        self.enc1 = DoubleConv(1, 64)
        self.enc2 = DoubleConv(64, 128)
        self.enc3 = DoubleConv(128, 256)
        self.enc4 = DoubleConv(256, 512)

        self.pool = nn.MaxPool2d(2)

        # Bottleneck
        self.bottleneck = DoubleConv(512, 1024)

        # Decoder
        self.up4 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.dec4 = DoubleConv(1024, 512)

        self.up3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(512, 256)

        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(256, 128)

        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(128, 64)

        # Output layer (1 channel → tumor mask)
        self.out = nn.Conv2d(64, 1, kernel_size=1)

    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        # Bottleneck
        b = self.bottleneck(self.pool(e4))

        # Decoder
        d4 = self.up4(b)
        d4 = self.dec4(torch.cat([d4, e4], dim=1))

        d3 = self.up3(d4)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))

        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        return torch.sigmoid(self.out(d1))  # sigmoid for binary mask


# ------------------------------------------------
# Initialize model
# ------------------------------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = UNet().to(device)

print("Model initialized on:", device)


# ------------------------------------------------
# Test model with one batch
# ------------------------------------------------

test_images, test_masks = next(iter(train_loader))
test_images = test_images.to(device)

test_outputs = model(test_images)

print("Model output shape:", test_outputs.shape)


# ============================================================
# STEP 6: Training the Model
# ============================================================

# -------------------------
# Dice Loss (Medical Metric)
# -------------------------

def dice_loss(pred, target, smooth=1e-6):
    """
    Dice loss for binary segmentation
    """
    pred = pred.view(-1)
    target = target.view(-1)

    intersection = (pred * target).sum()
    dice = (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)

    return 1 - dice


# -------------------------
# Optimizer & settings
# -------------------------

optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
num_epochs = 30   # keep small for testing


# -------------------------
# Training Loop
# -------------------------

for epoch in range(num_epochs):
    model.train()
    train_loss = 0

    for images, masks in train_loader:
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = dice_loss(outputs, masks)

        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    train_loss /= len(train_loader)


    # -------------------------
    # Validation
    # -------------------------
    model.eval()
    val_loss = 0

    with torch.no_grad():
        for images, masks in val_loader:
            images = images.to(device)
            masks = masks.to(device)

            outputs = model(images)
            loss = dice_loss(outputs, masks)
            val_loss += loss.item()

    val_loss /= len(val_loader)

    print(
        f"Epoch [{epoch+1}/{num_epochs}] "
        f"Train Loss: {train_loss:.4f} "
        f"Validation Loss: {val_loss:.4f}"
    )
