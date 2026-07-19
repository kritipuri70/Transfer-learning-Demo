import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras import layers, models

IMG_SIZE = (224,224)
BATCH_SIZE = 32

train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    "dataset/train",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)


val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    "dataset/validation",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

base_model = ResNet50(
    weights="imagenet",
    include_top=False,  #removes the original classifier , beacuse our image net is trained on 1000 classes and we hae only 2
    input_shape=(224,224,3)# 3 means number of color channels: RGB
)

base_model.trainable = False #freeze all the layers 

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation="relu"), #Learns patterns specific to your dataset (e.g., distinguishing cats from dogs) using 128 neurons.
    layers.Dropout(0.3), #Randomly disables 30% of neurons during training to reduce overfitting and improve generalization.
    layers.Dense(2, activation="softmax")  #Outputs the probabilities for the two classes (Cat and Dog), and the class with the highest probability becomes the prediction.
])

model.compile(
    optimizer="adam",
    #Adam updates the model's weights after each batch to reduce prediction errors and improve learning.
    loss="sparse_categorical_crossentropy",
    #Measures how different the model's predicted probabilities are from the correct class labels
    metrics=["accuracy"]
    #Calculates the percentage of images the model classifies correctly during training and validation.
)

model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=5
)
#starts the training process
#Start training using train_ds, check performance on val_ds after each round, and repeat the learning process 5 times.

model.save("model.keras")