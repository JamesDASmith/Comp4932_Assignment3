import matplotlib.pyplot as plt
from skimage import io, color, feature
import numpy as np

# Step 1: Import the cells image
# Ensure 'cell.tif' is in your current working directory.
try:
    img = io.imread('cell.tif')
except FileNotFoundError:
    print("Error: 'cell.tif' not found. Please ensure it is in the same directory.")
    exit()

# The Canny edge detector requires a grayscale image.
# If the image has multiple channels (e.g., RGB), convert it to grayscale.
if img.ndim == 3:
    img = color.rgb2gray(img)
else:
    # Normalize to 0.0 - 1.0 range to keep threshold behavior consistent
    img = img.astype(float) / np.max(img)

# Step 2: Run Canny edge detector using default parameters
# scikit-image's default sigma is 1.0
edges_default = feature.canny(img)

# Step 4: Choose the parameters (thresholds and sigma) and run again
# Parameter Tuning:
# - Increasing sigma blurs out the background noise.
# - Setting low and high thresholds helps ignore weak gradient responses.
chosen_sigma = 2.5

# Note: Python's gradient calculations might scale slightly differently than MATLAB's.
# The thresholds below are conceptually similar, but you may need to adjust them
# (e.g., 0.1 and 0.3) depending on how scikit-image interprets the normalized gradients.
chosen_low_thresh = 0.05
chosen_high_thresh = 0.15

# Run optimized Canny
edges_optimized = feature.canny(
    img,
    sigma=chosen_sigma,
    low_threshold=chosen_low_thresh,
    high_threshold=chosen_high_thresh
)

# Step 5: Display the images in a single figure
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.canvas.manager.set_window_title('Canny Edge Detection Comparison')

# Original Image
axes[0].imshow(img, cmap='gray')
axes[0].set_title('Original')
axes[0].axis('off')

# Default Canny
axes[1].imshow(edges_default, cmap='gray')
axes[1].set_title('Canny (Default)')
axes[1].axis('off')

# Optimized Canny
axes[2].imshow(edges_optimized, cmap='gray')
axes[2].set_title('Canny (Optimized)')
axes[2].axis('off')

# Adjust layout and show the plot
plt.tight_layout()
plt.show()