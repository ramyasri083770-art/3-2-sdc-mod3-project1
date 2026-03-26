import numpy as np
import tensorflow as tf
from src.model import build_crnn
from src.preprocessing import segment_lines
import cv2
import os

# Character set mapping
characters = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~ "
char_to_num = {char: i for i, char in enumerate(characters)}
num_to_char = {i: char for i, char in enumerate(characters)}

def decode_prediction(pred):
    """
    Decodes the output of the CRNN model using CTC greedy search.
    """
    input_len = np.ones(pred.shape[0]) * pred.shape[1]
    # Use greedy search. For better accuracy, use beam search.
    results = tf.keras.backend.ctc_decode(pred, input_length=input_len, greedy=True)[0][0]
    
    # Iterate over the results and convert back to characters
    output_text = []
    for res in results:
        res = tf.gather(res, tf.where(tf.math.not_equal(res, -1)))
        res = tf.strings.reduce_join([num_to_char.get(int(c), "") for c in res.numpy().flatten()]).numpy().decode("utf-8")
        output_text.append(res)
    return output_text

class OCRSystem:
    def __init__(self, weight_path=None):
        self.img_width = 256
        self.img_height = 32
        self.num_classes = len(characters)
        self.model = build_crnn(self.img_width, self.img_height, self.num_classes)
        
        if weight_path and os.path.exists(weight_path):
            self.model.load_weights(weight_path)
            print("Loaded pre-trained weights.")
        else:
            print("Warning: No weights loaded. Model will produce random results.")

    def predict_line(self, line_img_path):
        # Preprocess line image
        img = cv2.imread(line_img_path, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (self.img_height, self.img_width)) # Note: CRNN often uses transposed/rotated inputs
        img = img.astype(np.float32) / 255.0
        img = np.expand_dims(img, axis=-1)
        img = np.expand_dims(img, axis=0) # Batch dimension
        
        # Inference
        preds = self.model.predict(img)
        text = decode_prediction(preds)[0]
        return text

    def digitize_document(self, img_path):
        print(f"Digitizing: {img_path}")
        lines = segment_lines(img_path)
        full_text = []
        
        for line_path in lines:
            text = self.predict_line(line_path)
            full_text.append(text)
            
        return "\n".join(full_text)

if __name__ == "__main__":
    ocr = OCRSystem()
    # Example usage:
    # text = ocr.digitize_document("data/images/test.png")
    # print(text)
