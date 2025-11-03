import os
import cv2
import typing
import numpy as np
import pandas as pd
from tqdm import tqdm
from mltu.utils.text_utils import ctc_decoder, get_cer
from mltu.configs import BaseModelConfigs
import tensorflow as tf

# Define CTC Loss function


def ctc_loss(y_true, y_pred, char_list):
    label_length = tf.cast(tf.reduce_sum(
        tf.cast(tf.not_equal(y_true, 0), tf.int32), axis=1), tf.int32)
    logit_length = tf.cast(
        tf.fill([tf.shape(y_pred)[0]], tf.shape(y_pred)[1]), tf.int32)
    loss = tf.nn.ctc_loss(
        labels=tf.cast(y_true, tf.int32),
        logits=y_pred,
        label_length=label_length,
        logit_length=logit_length,
        blank_index=len(char_list) - 1  # Last char is usually blank
    )
    return tf.reduce_mean(loss)


class ImageToWordModel:
    def __init__(self, model_path: str, char_list: typing.Union[str, list]):
        self.char_list = char_list
        self.model = tf.keras.models.load_model(
            model_path, 
            custom_objects={'CTCloss': lambda y_true, y_pred: ctc_loss(y_true, y_pred, char_list)}
        )
        
        self.model.compile(optimizer=tf.keras.optimizers.Adam(), loss="categorical_crossentropy")

        print("✅ Model loaded successfully!")
        print(self.model.summary())  # Print model architecture for debugging

        self.input_shape = self.model.input_shape[1:3]  # (height, width)

    def predict(self, image: np.ndarray):
        if image is None:
            raise ValueError("Received None image")
    
        print(f"Original image shape: {image.shape}")

        # Resize image to match model input
        image = cv2.resize(image, (self.input_shape[1], self.input_shape[0]))

        print(f"Resized image shape: {image.shape}")

        # Convert grayscale to RGB
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif image.shape[-1] == 1:
            image = np.repeat(image, 3, axis=-1)

        # Normalize pixel values
        image = image.astype(np.float32) / 255.0
        image = np.expand_dims(image, axis=0)  # Add batch dimension

        print("Running model prediction...")
        preds = self.model.predict(image)

        print(f"Raw model output: {preds}")

        # Decode prediction
        text = ctc_decoder(preds, self.char_list)[0]
        print(f"OCR Output: {text}")

        return text


if __name__ == "__main__":
    base_path = "C:\\Users\\abhay\\OneDrive\\Desktop\\IAM_dataset_project\\Models\\202502240957"
    configs_path = os.path.join(base_path, "configs.yaml")
    model_path = os.path.join(base_path, "model.h5")
    df_path = os.path.join(base_path, "val.csv")

    # Load configurations
    configs = BaseModelConfigs.load(configs_path)
    char_list = configs.vocab

    # Ensure the CSV file exists
    if not os.path.exists(df_path):
        raise FileNotFoundError(f"CSV file not found: {df_path}")

    # Load dataset with error handling
    try:
        df = pd.read_csv(df_path)
    except Exception as e:
        raise ValueError(f"Error reading CSV file: {e}")

    # Remove spaces from column names
    df.columns = df.columns.str.strip()
    print("CSV Columns:", df.columns.tolist())  # Debugging output

    # Handle missing column headers
    if list(df.columns) == ['0', '1']:  # CSV was saved without headers
        print("Warning: CSV does not have column names. Assigning manually...")
        df.columns = ["image_path", "label"]

    # Check if the expected columns exist
    expected_columns = {"image_path", "label"}
    missing_columns = expected_columns - set(df.columns)
    if missing_columns:
        raise KeyError(f"Missing columns in CSV: {missing_columns}")

    model = ImageToWordModel(model_path, char_list)

    accum_cer = []
    for index, row in tqdm(df.iterrows(), total=df.shape[0]):
        image_path = row['image_path']
        label = row['label']

        if not os.path.exists(image_path):
            print(f"Error: Image file not found - {image_path}")
            continue

        image = cv2.imread(image_path)
        if image is None:
            print(f"Error: Could not read image at {image_path}")
            continue

        prediction_text = model.predict(image)
        cer = get_cer(prediction_text, label)
        print(
            f"Image: {image_path}, Label: {label}, Prediction: {prediction_text}, CER: {cer}")
        accum_cer.append(cer)

    print(f"Average CER: {np.mean(accum_cer)}")
