import tensorflow as tf
from tensorflow.keras import layers, models

def build_crnn(img_width, img_height, num_classes):
    """
    CRNN (CNN + RNN + CTC) Architecture
    """
    input_img = layers.Input(shape=(img_width, img_height, 1), name="image", dtype="float32")
    
    # Convolutional Layers
    x = layers.Conv2D(32, (3, 3), activation="relu", padding="same", name="Conv1")(input_img)
    x = layers.MaxPooling2D((2, 2), name="pool1")(x)
    
    x = layers.Conv2D(64, (3, 3), activation="relu", padding="same", name="Conv2")(x)
    x = layers.MaxPooling2D((2, 2), name="pool2")(x)
    
    # Reshaping for RNN
    # Current shape is (W/4, H/4, 64)
    # We want to treat the width as the time dimension for LSTM
    new_shape = ((img_width // 4), (img_height // 4) * 64)
    x = layers.Reshape(target_shape=new_shape, name="reshape")(x)
    x = layers.Dense(64, activation="relu", name="dense1")(x)
    x = layers.Dropout(0.2)(x)
    
    # Bidirectional RNN
    x = layers.Bidirectional(layers.LSTM(128, return_sequences=True, dropout=0.25))(x)
    x = layers.Bidirectional(layers.LSTM(64, return_sequences=True, dropout=0.25))(x)
    
    # Output Layer
    # num_classes + 1 (for CTC blank character)
    output = layers.Dense(num_classes + 1, activation="softmax", name="dense2")(x)
    
    model = models.Model(inputs=input_img, outputs=output, name="crnn_model")
    
    return model

def ctc_loss(y_true, y_pred):
    """
    CTC Loss wrapper for training
    """
    batch_len = tf.cast(tf.shape(y_true)[0], dtype="int64")
    input_length = tf.cast(tf.shape(y_pred)[1], dtype="int64")
    label_length = tf.cast(tf.shape(y_true)[1], dtype="int64")

    input_length = input_length * tf.ones(shape=(batch_len, 1), dtype="int64")
    label_length = label_length * tf.ones(shape=(batch_len, 1), dtype="int64")

    loss = tf.keras.backend.ctc_batch_cost(y_true, y_pred, input_length, label_length)
    return loss

if __name__ == "__main__":
    # Char set: A-Z, a-z, 0-9, space, punctuation (~70-80 chars)
    model = build_crnn(256, 32, 80)
    model.summary()
