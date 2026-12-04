import numpy as np
import matplotlib.pyplot as plt

# 1. Load the Stage 2 tensor [Channels, Height, Width] -> [3, 224, 224]
file_path = "processed_cascade/dev/stage2/gnsz/aaaaacaf_s001_t000_s2_chk0.npy"
tensor = np.load(file_path)

# 2. Extract individual modalities
stft_channel = tensor[0, :, :]   # Channel 0: STFT Spectrogram
cwt_channel  = tensor[1, :, :]   # Channel 1: CWT Scalogram
gaf_channel  = tensor[2, :, :]   # Channel 2: GAF Matrix

# 3. Reconstruct combined RGB image [Height, Width, Channels]
rgb_image = np.transpose(tensor, (1, 2, 0))

# 4. Plot individual channels and the composite image side-by-side
fig, axes = plt.subplots(1, 4, figsize=(20, 5))

# Channel 0: STFT
im0 = axes[0].imshow(stft_channel, cmap='magma', origin='upper')
axes[0].set_title("Channel 0 (Red)\nSTFT Spectrogram", fontsize=12)
axes[0].axis("off")
fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

# Channel 1: CWT
im1 = axes[1].imshow(cwt_channel, cmap='viridis', origin='upper')
axes[1].set_title("Channel 1 (Green)\nCWT Scalogram", fontsize=12)
axes[1].axis("off")
fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

# Channel 2: GAF
im2 = axes[2].imshow(gaf_channel, cmap='cividis', origin='upper')
axes[2].set_title("Channel 2 (Blue)\nGAF Heatmap", fontsize=12)
axes[2].axis("off")
fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

# Combined RGB
axes[3].imshow(rgb_image)
axes[3].set_title("Fused Input\nRGB Composite", fontsize=12)
axes[3].axis("off")

plt.tight_layout()
plt.show()