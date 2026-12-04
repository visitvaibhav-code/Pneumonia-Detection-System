def train_model(model, train_data, val_data):

    history = model.fit(
        train_data,
        epochs=6,
        validation_data=val_data
    )

    print("Training completed!")

    return history