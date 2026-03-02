import cv2
import os
import numpy as np
from skimage.morphology import skeletonize, remove_small_objects

def preprocess_spirals(input_folder, output_folder, size=(224, 224)):
    # Create output directory if it doesn't exist
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    for filename in os.listdir(input_folder):
        if filename.endswith((".png", ".jpg", ".jpeg")):
            # Load image
            img_path = os.path.join(input_folder, filename)
            img = cv2.imread(img_path)

            # 1. Convert to Grayscale 
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            # 2. Resize to Fixed Resolution 
            # Standardizing to 224x224 for CC-Net/ViT backbones
            resized = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)

            # 3. Artifact Removal: CLAHE (Contrast Limited Adaptive Histogram Equalization)
            # Removes shadows and balances lighting 
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            enhanced = clahe.apply(resized)

            # 4. Remove Noise: Median Blur 
            # Best for salt-and-pepper noise from scanning
            denoised = cv2.medianBlur(enhanced, 3)

            # 5. Binarization: Otsu’s Thresholding 
            # Automatically isolates the spiral foreground
            _, binary = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

            # 5.5 Remove Small Artifacts (Dots)
            # Removes connected components smaller than 'min_size' pixels
            binary_bool = binary > 0
            cleaned = remove_small_objects(binary_bool, min_size=50)

            # 6. Image Thinning (Skeletonization) 
            # Isolates the motor movement (tremors) to a 1-pixel width
            skeleton = skeletonize(cleaned)
            skeleton_img = (skeleton * 255).astype(np.uint8)

            # 7. Normalize Pixel Intensities 
            # Scales values to [0, 1] range for deep learning stability
            final_output = skeleton_img.astype(float) / 255.0

            # Save the preprocessed image
            save_path = os.path.join(output_folder, f"preprocessed_{filename}")
            cv2.imwrite(save_path, (final_output * 255).astype(np.uint8))
            print(f"Processed: {filename}")

# Usage: Update these paths for your project
input_dir = 'Spiral_wave_freeWriting_dataset/spiral/training/parkinson'
output_dir = 'processed_spirals/parkinson'

preprocess_spirals(input_dir, output_dir)