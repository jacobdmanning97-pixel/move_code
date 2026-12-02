import cv2
import numpy as np
from PIL import Image

input_path = r"C:\Users\jacob\OneDrive\Pictures\Untitled.png"
output_path = "Untitled_transparent.png"

# Load original image
image = np.array(Image.open(input_path).convert("RGBA"))

# Extract grayscale image
gray = cv2.cvtColor(image[:, :, :3], cv2.COLOR_RGB2GRAY)

# Identify white component
white_mask = (gray > 200).astype(np.uint8) * 255

# Bridge narrow black electrode lines
kernel_size = 11
kernel = cv2.getStructuringElement(
    cv2.MORPH_ELLIPSE,
    (kernel_size, kernel_size)
)

closed_mask = cv2.morphologyEx(
    white_mask,
    cv2.MORPH_CLOSE,
    kernel
)

# Find external contours
contours, _ = cv2.findContours(
    closed_mask,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

# Select largest contour
largest_contour = max(contours, key=cv2.contourArea)

# Create solid component mask
mask = np.zeros(gray.shape, dtype=np.uint8)

cv2.drawContours(
    mask,
    [largest_contour],
    -1,
    255,
    thickness=cv2.FILLED,
    lineType=cv2.LINE_AA
)

# Change ONLY the alpha channel
image[:, :, 3] = mask

# Save transparent PNG
Image.fromarray(image).save(output_path)

print("Saved:", output_path)