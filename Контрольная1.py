import tensorflow as tf
from tensorflow.keras import layers, models, datasets
from tensorflow.keras.utils import to_categorical
import numpy as np
import matplotlib.pyplot as plt

(train_imgs, train_labels), (test_imgs, test_labels) = datasets.cifar10.load_data()
train_imgs = train_imgs.astype("float32") / 255.0
test_imgs = test_imgs.astype("float32") / 255.0

train_labels_10class = to_categorical(train_labels, 10)
test_labels_10class = to_categorical(test_labels, 10)

train_labels_binary = (train_labels >= 5).astype("float32")
test_labels_binary = (test_labels >= 5).astype("float32")


def create_10class_cnn():
    network = models.Sequential()
    
    network.add(layers.Conv2D(32, (3, 3), activation="relu", padding="same", input_shape=(32, 32, 3)))
    network.add(layers.BatchNormalization())
    network.add(layers.Conv2D(32, (3, 3), activation="relu", padding="same"))
    network.add(layers.BatchNormalization())
    network.add(layers.MaxPooling2D((2, 2)))
    network.add(layers.Dropout(0.2))
    
    network.add(layers.Conv2D(64, (3, 3), activation="relu", padding="same"))
    network.add(layers.BatchNormalization())
    network.add(layers.Conv2D(64, (3, 3), activation="relu", padding="same"))
    network.add(layers.BatchNormalization())
    network.add(layers.MaxPooling2D((2, 2)))
    network.add(layers.Dropout(0.3))
    
    network.add(layers.Conv2D(128, (3, 3), activation="relu", padding="same"))
    network.add(layers.BatchNormalization())
    network.add(layers.Conv2D(128, (3, 3), activation="relu", padding="same"))
    network.add(layers.BatchNormalization())
    network.add(layers.MaxPooling2D((2, 2)))
    network.add(layers.Dropout(0.4))
    
    network.add(layers.Flatten())
    network.add(layers.Dense(256, activation="relu"))
    network.add(layers.BatchNormalization())
    network.add(layers.Dropout(0.5))
    network.add(layers.Dense(10, activation="softmax"))
    
    return network


def create_binary_cnn():
    network = models.Sequential()
    
    network.add(layers.Conv2D(32, (3, 3), activation="relu", padding="same", input_shape=(32, 32, 3)))
    network.add(layers.BatchNormalization())
    network.add(layers.Conv2D(32, (3, 3), activation="relu", padding="same"))
    network.add(layers.BatchNormalization())
    network.add(layers.MaxPooling2D((2, 2)))
    network.add(layers.Dropout(0.2))
    
    network.add(layers.Conv2D(64, (3, 3), activation="relu", padding="same"))
    network.add(layers.BatchNormalization())
    network.add(layers.Conv2D(64, (3, 3), activation="relu", padding="same"))
    network.add(layers.BatchNormalization())
    network.add(layers.MaxPooling2D((2, 2)))
    network.add(layers.Dropout(0.3))
    
    network.add(layers.Conv2D(128, (3, 3), activation="relu", padding="same"))
    network.add(layers.BatchNormalization())
    network.add(layers.Conv2D(128, (3, 3), activation="relu", padding="same"))
    network.add(layers.BatchNormalization())
    network.add(layers.MaxPooling2D((2, 2)))
    network.add(layers.Dropout(0.4))
    
    network.add(layers.Flatten())
    network.add(layers.Dense(256, activation="relu"))
    network.add(layers.BatchNormalization())
    network.add(layers.Dropout(0.5))
    network.add(layers.Dense(1, activation="sigmoid"))
    
    return network


def run_experiment(model, x_tr, y_tr, x_te, y_te, loss_fn, epochs_num=30, batch=64):
    model.compile(optimizer="adam", loss=loss_fn, metrics=["accuracy"])
    training_log = model.fit(
        x_tr, y_tr,
        batch_size=batch,
        epochs=epochs_num,
        validation_split=0.15,
        verbose=1
    )
    test_loss_val, test_acc_val = model.evaluate(x_te, y_te, verbose=0)
    return test_acc_val, training_log

print(" Эксперимент 1: categorical_crossentropy")
model_a = create_10class_cnn()
accuracy_cat, history_cat = run_experiment(
    model_a, train_imgs, train_labels_10class, 
    test_imgs, test_labels_10class, "categorical_crossentropy"
)

print("\n  Эксперимент 2: binary_crossentropy")
model_b = create_binary_cnn()
accuracy_bin, history_bin = run_experiment(
    model_b, train_imgs, train_labels_binary,
    test_imgs, test_labels_binary, "binary_crossentropy"
)

print("\n  Эксперимент 3: mean_squared_error")
model_c = create_10class_cnn()
accuracy_mse, history_mse = run_experiment(
    model_c, train_imgs, train_labels_10class,
    test_imgs, test_labels_10class, "mean_squared_error"
)

# Итоговые результаты
print("\n" + "="*45)
print("итоговая точность на тестовой выборке: ")
print("="*45)
print(f"categorical_crossentropy  →  {accuracy_cat*100:.2f}%")
print(f"binary_crossentropy       →  {accuracy_bin*100:.2f}%")
print(f"mean_squared_error        →  {accuracy_mse*100:.2f}%")

# Визуализация
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(history_cat.history["accuracy"], label="categorical", linewidth=2)
ax1.plot(history_bin.history["accuracy"], label="binary", linewidth=2)
ax1.plot(history_mse.history["accuracy"], label="MSE", linewidth=2)
ax1.set_title("Training accuracy over epochs", fontsize=12)
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Accuracy")
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.plot(history_cat.history["val_accuracy"], label="categorical", linewidth=2)
ax2.plot(history_bin.history["val_accuracy"], label="binary", linewidth=2)
ax2.plot(history_mse.history["val_accuracy"], label="MSE", linewidth=2)
ax2.set_title("Validation accuracy over epochs", fontsize=12)
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Accuracy")
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()