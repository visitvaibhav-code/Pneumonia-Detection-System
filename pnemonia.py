
import tensorflow as tf
from tensorflow.keras.utils import image_dataset_from_directory
import os
import matplotlib.pyplot as plt

dataset = "Dataset/chest_xray"

TRAIN_DIR = os.path.join(dataset, "train")
TEST_DIR = os.path.join(dataset, "test")
VAL_DIR = os.path.join(dataset, "val")

image = (224,224)
batch = 16

train = image_dataset_from_directory(
    TRAIN_DIR,
    batch_size=batch,
    image_size = image,
    label_mode = 'binary',
    color_mode = 'grayscale'
)

test = image_dataset_from_directory(
    TEST_DIR,
    batch_size=batch,
    image_size = image,
    label_mode = 'binary',
    color_mode = 'grayscale',
    shuffle=False
)

val = image_dataset_from_directory(
    VAL_DIR,
    batch_size = batch,
    image_size = image,
    label_mode = 'binary',
    color_mode = 'grayscale'
)

# Normalize pixel values between 0 and 1
normalization_layer = tf.keras.layers.Rescaling(1./255)

train_data = train.map(
    lambda x, y: (normalization_layer(x), y)
)

test_data = test.map(
    lambda x, y: (normalization_layer(x), y)
)

val_data = val.map(
    lambda x, y: (normalization_layer(x), y)
)  

# Build CNN model
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(224, 224, 1)),

    tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),
    tf.keras.layers.MaxPooling2D(2, 2),

    tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
    tf.keras.layers.MaxPooling2D(2, 2),

    tf.keras.layers.Conv2D(128, (3, 3), activation="relu"),
    tf.keras.layers.MaxPooling2D(2, 2),

    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.5),

    tf.keras.layers.Dense(1, activation="sigmoid")
])

# Compile model
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# Train the model
history = model.fit(
    train_data,
    epochs=6,
    validation_data=val_data
)

print("Training completed!")

# Display model architecture
model.summary()


# Get model predictions
predictions = model.predict(test_data)

# Convert probabilities into class labels
y_pred = (predictions.flatten() >= 0.5).astype(int)

# Evaluate model on test dataset
test_loss, test_accuracy = model.evaluate(test_data)

print("Test Loss:", test_loss)
print("Test Accuracy:", test_accuracy * 100, "%")

# Get the first batch from test dataset
images, labels = next(iter(test_data))

# Select the first image
img = images[1].numpy().squeeze()

# Display image
plt.imshow(img, cmap="gray")
plt.title("Actual: " + test.class_names[int(labels[1].numpy())])
plt.axis("off")
plt.show()