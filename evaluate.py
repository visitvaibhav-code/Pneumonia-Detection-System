
import numpy as np
import tensorflow as tf

def evaluate_model(model, test_data):

    # Get model predictions
    predictions = model.predict(test_data)

    # Convert softmax predictions into class labels
    y_pred = np.argmax(predictions, axis=1)

    # Get actual labels
    y_true = np.concatenate([
        np.argmax(labels.numpy(), axis=1)
        for images, labels in test_data
    ])

    # Display prediction distribution
    print("\nPrediction Distribution:")
    print("NORMAL:", np.sum(y_pred == 0))
    print("PNEUMONIA:", np.sum(y_pred == 1))

    # Display actual distribution
    print("\nActual Distribution:")
    print("NORMAL:", np.sum(y_true == 0))
    print("PNEUMONIA:", np.sum(y_true == 1))

    # Confusion matrix
    confusion = tf.math.confusion_matrix(
        y_true,
        y_pred,
        num_classes=2
    )

    print("\nConfusion Matrix:")
    print(confusion.numpy())

    # Evaluate model
    loss, accuracy = model.evaluate(test_data)

    print("\nTest Loss:", loss)
    print("Test Accuracy:", accuracy * 100, "%")
