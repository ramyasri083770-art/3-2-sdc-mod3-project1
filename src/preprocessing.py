import cv2
import numpy as np
import os

def preprocess_image(image_path):
    """
    Load image and apply basic preprocessing: grayscale and thresholding.
    """
    img = cv2.imread(image_path)
    if img is None:
        return None
    
    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Apply Otsu's thresholding
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    return gray, thresh

def segment_lines(image_path, output_dir="temp_lines"):
    """
    Segment a document image into individual lines using Horizontal Projection Profile.
    """
    gray, thresh = preprocess_image(image_path)
    if gray is None:
        return []

    # Get horizontal projection
    h_proj = np.sum(thresh, axis=1)
    
    # Find rows where there is text
    upper_bounds = []
    lower_bounds = []
    
    is_text = False
    for i, val in enumerate(h_proj):
        if not is_text and val > 0:
            upper_bounds.append(i)
            is_text = True
        elif is_text and val == 0:
            lower_bounds.append(i)
            is_text = False
            
    if is_text:
        lower_bounds.append(len(h_proj))

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    line_images = []
    for i, (upper, lower) in enumerate(zip(upper_bounds, lower_bounds)):
        # Filter out lines that are too small (noise)
        if lower - upper < 10:
            continue
            
        line_img = gray[upper:lower, :]
        line_path = os.path.join(output_dir, f"line_{i}.png")
        cv2.imwrite(line_path, line_img)
        line_images.append(line_path)
        
    return line_images

if __name__ == "__main__":
    # Test on one image
    img_path = r"e:\ASDC-2025\3-2\Soft-computing-ML\Soft-Computing-Projects\Module-3\Project-1\data\images\Screenshot 2026-03-10 112735.png"
    lines = segment_lines(img_path)
    print(f"Segmented {len(lines)} lines.")
