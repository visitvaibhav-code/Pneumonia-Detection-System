import os
import tensorflow as tf
from tensorflow.keras.utils import image_dataset_from_directory

def load_data():

    dataset = "Dataset/chest_xray"

    TRAIN_DIR = os.path.join(dataset,"train")
    TEST_DIR = os.path.join(dataset,"test")
    VAL_DIR = os.path.join(dataset,"val")

    image_size = (224,224)
    batch_size = 16

    train = image_dataset_from_directory(
        TRAIN_DIR,
        image_size=image_size,
        batch_size=batch_size,
        label_mode="categorical",
        color_mode="rgb",
        shuffle=True,
        seed=42,
        validation_split=None,
    )

    test = image_dataset_from_directory(
            TEST_DIR,
            image_size=image_size,
            batch_size=batch_size,
            label_mode="categorical",
            color_mode="rgb",
            shuffle=False,
            seed=42,
            validation_split=None,
        )

    val = image_dataset_from_directory(
        VAL_DIR,
        image_size=image_size,
        batch_size=batch_size,
        label_mode="categorical",
        color_mode="rgb",
        shuffle=False,
        seed=42,
        validation_split=None
    )

    # Normalize images
    normalization = tf.keras.layers.Rescaling(1./255)

    train_data = train.map(
        lambda x, y: (normalization(x), y)
    )

    test_data = test.map(
        lambda x, y: (normalization(x), y)
    )

    val_data = val.map(
        lambda x, y: (normalization(x), y)
    )

    class_names = train.class_names

    return train_data, test_data, val_data, class_names