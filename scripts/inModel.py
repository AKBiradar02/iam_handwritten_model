import cv2
import typing
import numpy as np
import tensorflow as tf

from mltu.utils.text_utils import ctc_decoder, get_cer

class ImageToWordModel:
    def __init__(self, model_path: str, char_list: typing.Union[str, list]):
        # Ensure model_path ends with .h5
        if not model_path.endswith(".h5"):
            raise ValueError(f"Invalid model file: {model_path}. Expected a .h5 file.")

        self.model = tf.keras.models.load_model(model_path, compile=False)
        self.char_list = char_list
        self.input_shape = self.model.input_shape[1:3]  # Extract input shape (height, width)

    def predict(self, image: np.ndarray):
        image = cv2.resize(image, (self.input_shape[1], self.input_shape[0]))
        image = image.astype(np.float32) / 255.0

        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

        image_pred = np.expand_dims(image, axis=0)

        preds = self.model.predict(image_pred)

        text = ctc_decoder(preds, self.char_list)[0]
        return text

if __name__ == "__main__":
    import pandas as pd
    from tqdm import tqdm
    from mltu.configs import BaseModelConfigs

    # Load model configurations
    configs = BaseModelConfigs.load("C:\\Users\\abhay\\OneDrive\\Desktop\\IAM_dataset_project\\Models\\202502251136\\configs.yaml")

    # Ensure correct model path
    model_path = "C:\\Users\\abhay\\OneDrive\\Desktop\\IAM_dataset_project\\Models\\202502251136\\model.h5"

    # Load the trained model
    model = ImageToWordModel(model_path=model_path, char_list=configs.vocab)

    # Load validation dataset
    df = pd.read_csv("C:\\Users\\abhay\\OneDrive\\Desktop\\IAM_dataset_project\\Models\\202502251136\\val.csv").values.tolist()

    accum_cer = []
    for image_path, label in tqdm(df):
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

        prediction_text = model.predict(image)

        cer = get_cer(prediction_text, label)
        print(f"Image: {image_path}, Label: {label}, Prediction: {prediction_text}, CER: {cer}")

        accum_cer.append(cer)

    print(f"Average CER: {np.average(accum_cer)}")
