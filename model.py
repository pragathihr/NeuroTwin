import json
import os
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet import preprocess_input

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 10
MODEL_PATH = 'autism_model.h5'
CLASS_MAP_PATH = 'class_to_idx.json'

class AutismDataset:
    def __init__(self, csv_file, img_dir, class_to_idx=None):
        self.df = pd.read_csv(csv_file)
        self.df = self.df.drop_duplicates(subset=['filename'])
        self.img_dir = img_dir
        if class_to_idx is None:
            classes = sorted(self.df['class'].unique())
            self.class_to_idx = {cls: idx for idx, cls in enumerate(classes)}
        else:
            self.class_to_idx = class_to_idx

        self.paths = [os.path.join(self.img_dir, filename) for filename in self.df['filename']]
        self.labels = [self.class_to_idx[label] for label in self.df['class']]

    def _parse_image(self, path, label):
        image = tf.io.read_file(path)
        image = tf.image.decode_jpeg(image, channels=3)
        image = tf.image.resize(image, IMAGE_SIZE)
        image = preprocess_input(image)
        return image, label

    def dataset(self, batch_size=BATCH_SIZE, shuffle=True):
        dataset = tf.data.Dataset.from_tensor_slices((self.paths, self.labels))
        dataset = dataset.map(self._parse_image, num_parallel_calls=tf.data.AUTOTUNE)
        if shuffle:
            dataset = dataset.shuffle(buffer_size=1024)
        return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    @property
    def num_classes(self):
        return len(self.class_to_idx)

    @property
    def class_mapping(self):
        return self.class_to_idx


def build_model(num_classes, hidden_size=128):
    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3))
    backbone = ResNet50(include_top=False, weights='imagenet', pooling='avg')
    backbone.trainable = False
    features = backbone(inputs)
    sequence = layers.Reshape((1, features.shape[-1]))(features)
    x = layers.LSTM(hidden_size)(sequence)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    return models.Model(inputs, outputs)


def get_device_info():
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        return 'GPU', [gpu.name for gpu in gpus]
    return 'CPU', []


def main():
    processed_dir = 'autism_images_processed'
    train_csv = os.path.join(processed_dir, 'train_annotations_normalized.csv')
    val_csv = os.path.join(processed_dir, 'valid_annotations_normalized.csv')

    if not os.path.exists(train_csv) or not os.path.exists(val_csv):
        print('Run preprocess_autism_images.py first!')
        return

    train_dataset = AutismDataset(train_csv, 'autism images/train')
    val_dataset = AutismDataset(val_csv, 'autism images/valid', class_to_idx=train_dataset.class_mapping)

    train_data = train_dataset.dataset(shuffle=True)
    val_data = val_dataset.dataset(shuffle=False)

    model = build_model(train_dataset.num_classes)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy'],
    )

    print('Training on:', get_device_info()[0])
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
    ]

    model.fit(
        train_data,
        validation_data=val_data,
        epochs=EPOCHS,
        callbacks=callbacks,
    )

    model.save(MODEL_PATH)
    print(f'Model saved as {MODEL_PATH}')

    with open(CLASS_MAP_PATH, 'w', encoding='utf-8') as f:
        json.dump(train_dataset.class_mapping, f, indent=2)
    print(f'Class mapping saved as {CLASS_MAP_PATH}')


if __name__ == '__main__':
    main()