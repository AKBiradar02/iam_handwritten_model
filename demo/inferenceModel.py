import os
import typing
import numpy as np
import cv2
import pandas as pd
from tqdm import tqdm
import tensorflow as tf
from mltu.utils.text_utils import ctc_decoder, get_cer
from mltu.configs import BaseModelConfigs
from demo.m1 import build_model

class ImageToWordModel:
    def __init__(self, model_path: str, char_list: typing.Union[str, list]):
        self.char_list = char_list
        self.model = self.load_model(model_path)

    def load_model(self, model_path: str):
        return tf.keras.models.load_model(model_path, compile=False)

    def predict(self, image: np.ndarray):
        print("Original image shape:", image.shape)
        
        # Check model input shape
        print("Model input shape:", self.model.input_shape)
        
        # Convert image based on model input shape
        if self.model.input_shape[-1] == 1:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            image = np.expand_dims(image, axis=-1)  # Keep it single-channel
        else:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        image = cv2.resize(image, (configs.width, configs.height))
        print("Resized image shape:", image.shape)
        
        image_pred = np.expand_dims(image, axis=0).astype(np.float32) / 255.0
        print("Actual input shape for prediction:", image_pred.shape)
        
        preds = self.model.predict(image_pred)
        print("Raw predictions (top 5):", preds[0][:5])
        
        text_list = ctc_decoder(preds, self.char_list)
        text = text_list[0] if isinstance(text_list, list) and text_list else ""
        print("Decoded text:", text)
        return text

# Load model configs
model_dir = r"C:\\Users\\abhay\\OneDrive\\Desktop\\IAM_dataset_project\\Models\\202502242018"
config_path = os.path.join(model_dir, "configs.yaml")
configs = BaseModelConfigs.load(config_path)

# Verify correct vocabulary is loaded
print("Loaded vocabulary:", configs.vocab)

# Load trained H5 model
model_path = os.path.join(model_dir, "model.h5")
model = ImageToWordModel(model_path=model_path, char_list=configs.vocab)

# Load validation dataset
df = pd.read_csv(os.path.join(model_dir, "val.csv")).values.tolist()

accum_cer = []
for image_path, label in tqdm(df):
    image = cv2.imread(image_path)
    if image is None:
        print(f"⚠️ Error loading image: {image_path}")
        continue
    
    prediction_text = model.predict(image)
    
    print(f"Expected: {label}, Predicted: {prediction_text}")
    if not prediction_text:
        print("⚠️ Empty prediction detected!")
    
    cer = get_cer(str(prediction_text), str(label))
    print(f"CER: {cer}")
    accum_cer.append(cer)

print(f"Average CER: {np.average(accum_cer)}")
