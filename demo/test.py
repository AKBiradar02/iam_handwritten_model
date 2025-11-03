import os
import numpy as np
import tensorflow as tf
from random import sample
from keras.callbacks import EarlyStopping, ModelCheckpoint, TensorBoard, ReduceLROnPlateau
from mltu.preprocessors import ImageReader
from mltu.transformers import ImageResizer, LabelIndexer, LabelPadding
from mltu.augmentors import RandomBrightness, RandomRotate, RandomErodeDilate, RandomSharpen
from mltu.annotations.images import CVImage
from mltu.tensorflow.dataProvider import DataProvider
from mltu.tensorflow.losses import CTCloss
from mltu.tensorflow.callbacks import Model2onnx, TrainLogger
from mltu.tensorflow.metrics import CWERMetric
from demo.m1 import build_model
from demo.config1212 import ModelConfigs
import tarfile
from tqdm import tqdm
from zipfile import ZipFile
from urllib.request import urlopen
from io import BytesIO

# Enable GPU memory growth
try:
    [tf.config.experimental.set_memory_growth(gpu, True) for gpu in tf.config.experimental.list_physical_devices("GPU")]
except Exception as e:
    print(f"Error enabling memory growth for GPUs: {e}")

# Function to download and unzip files
def download_and_unzip(url, extract_to, chunk_size=1024 * 1024):
    try:
        print(f"Downloading dataset from {url}...")
        http_response = urlopen(url)
        total_size = int(http_response.length)
        data = b""

        # Progress bar for downloading
        for chunk in tqdm(iter(lambda: http_response.read(chunk_size), b""), total=(total_size // chunk_size) + 1):
            data += chunk

        # Extract ZIP
        with ZipFile(BytesIO(data)) as zip_file:
            zip_file.extractall(path=extract_to)
        print(f"Download and extraction complete. Files extracted to {extract_to}")
    except Exception as e:
        print(f"Error downloading or extracting dataset: {e}")

# Set paths
dataset_root = r"C:\\Users\\abhay\\OneDrive\\Desktop\\IAM_dataset_project\\datasets"
iam_words_path = os.path.join(dataset_root, "IAM_Words")

# Download and extract dataset if not already present
if not os.path.exists(iam_words_path):
    download_and_unzip("https://git.io/J0fjL", extract_to=dataset_root)

# Extract tar file if not extracted
tar_file_path = os.path.join(iam_words_path, "words.tgz")
if os.path.exists(tar_file_path):
    with tarfile.open(tar_file_path, "r:gz") as file:
        file.extractall(path=iam_words_path)
        print(f"Extracted tar file to {iam_words_path}")

# Prepare dataset
dataset, vocab, max_len = [], set(), 0
words_file = os.path.join(iam_words_path, "words.txt")

if os.path.exists(words_file):
    words = open(words_file, "r").readlines()
    missing_files = 0  # Counter for missing files

    for line in tqdm(words, desc="Processing words.txt"):
        if line.startswith("#"):
            continue

        line_split = line.split(" ")
        if line_split[1] == "err":
            continue

        folder1 = line_split[0][:3]
        folder2 = "-".join(line_split[0].split("-")[:2])
        file_name = line_split[0] + ".png"
        label = line_split[-1].strip("\n")

        rel_path = os.path.join(iam_words_path, "words", folder1, folder2, file_name)
        if not os.path.exists(rel_path):
            missing_files += 1
            continue

        dataset.append((rel_path, label))
        vocab.update(list(label))
        max_len = max(max_len, len(label))

    print(f"Total missing files: {missing_files}")
    print(f"Dataset size: {len(dataset)}")
else:
    raise FileNotFoundError(f"{words_file} not found. Ensure the dataset is correctly extracted.")

if not dataset:
    raise ValueError("No valid dataset entries found. Ensure the dataset is complete and paths are correct.")

# Reduce dataset size
reduced_dataset_size = 500000  # Adjust as needed
dataset = sample(dataset, min(reduced_dataset_size, len(dataset)))
print(f"Reduced dataset size: {len(dataset)}")

# Configure model
configs = ModelConfigs()
configs.vocab = "".join(sorted(vocab))
configs.max_text_length = max_len
configs.batch_size = 32  # Reduced batch size
configs.save()

# Data provider
data_provider = DataProvider(
    dataset=dataset,
    skip_validation=True,
    batch_size=configs.batch_size,
    data_preprocessors=[ImageReader(CVImage)],
    transformers=[
        ImageResizer(configs.width, configs.height, keep_aspect_ratio=False),
        LabelIndexer(configs.vocab),
        LabelPadding(max_word_length=configs.max_text_length, padding_value=len(vocab)),
    ],
)

train_data_provider, val_data_provider = data_provider.split(0.9)

# Data augmentation
train_data_provider.augmentors = [
    RandomBrightness(),
    RandomRotate(angle=10),
    RandomErodeDilate(),
    RandomSharpen(),
]

# Build model
model = build_model(
    input_dim=(configs.height, configs.width, 3),
    output_dim=len(configs.vocab),
)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=configs.learning_rate),
    loss=CTCloss(),
    metrics=[CWERMetric(padding_token=len(configs.vocab))],
)

model.summary(line_length=110)

# Callbacks
callbacks = [
    EarlyStopping(monitor="val_CER", patience=10, verbose=1, mode="min"),
    ModelCheckpoint(f"{configs.model_path}/model.h5", monitor="val_CER", verbose=1, save_best_only=True, mode="min"),
    TrainLogger(configs.model_path),
    TensorBoard(f"{configs.model_path}/logs", update_freq=1),
    ReduceLROnPlateau(monitor="val_CER", factor=0.9, patience=10, mode="auto", min_delta=1e-10),
    Model2onnx(f"{configs.model_path}/model.h5"),
]

# Train model
epochs = 10  # Increase the number of epochs
model.fit(
    train_data_provider,
    validation_data=val_data_provider,
    epochs=epochs,
    callbacks=callbacks,
)

# Save data providers
train_data_provider.to_csv(os.path.join(configs.model_path, "train.csv"))
val_data_provider.to_csv(os.path.join(configs.model_path, "val.csv"))