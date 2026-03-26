import os
import argparse
from src.inference import OCRSystem

def main():
    parser = argparse.ArgumentParser(description="OCR System for Document Digitization")
    parser.add_argument("--image", type=str, help="Path to a single image document")
    parser.add_argument("--dir", type=str, default="data/images", help="Directory containing images")
    parser.add_argument("--weights", type=str, help="Path to pre-trained model weights")
    args = parser.parse_args()

    ocr = OCRSystem(weight_path=args.weights)

    if args.image:
        text = ocr.digitize_document(args.image)
        print("--- Extracted Text ---")
        print(text)
    else:
        # Process directory
        if not os.path.exists(args.dir):
            print(f"Directory {args.dir} not found.")
            return

        for filename in os.listdir(args.dir):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                img_path = os.path.join(args.dir, filename)
                text = ocr.digitize_document(img_path)
                
                # Save output to a text file
                output_path = img_path.rsplit('.', 1)[0] + ".txt"
                with open(output_path, "w") as f:
                    f.write(text)
                print(f"Saved: {output_path}")

if __name__ == "__main__":
    main()
