from load_data import load_data
from model import create_model
from train import train_model
from evaluate import evaluate_model

# Step 1: Load dataset
train_data, test_data, val_data, class_names = load_data()

print("Classes:", class_names)

# Step 2: Create CNN model
model = create_model()

model.summary()

# Step 3: Train model
history = train_model(
    model,
    train_data,
    val_data
)

# Step 4: Evaluate model
evaluate_model(
    model,
    test_data
)

# Step 5: Save model
model.save("pneumonia_model.keras")

print("Model saved successfully!")