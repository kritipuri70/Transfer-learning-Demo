import numpy as np
import tensorflow as tf

model = tf.keras.models.load_model("model.keras")

img = tf.keras.utils.load_img(
    "dog.jpg",
    target_size=(224,224)
)


img_array = tf.keras.utils.img_to_array(img)
#Converts the image from pixels into a numerical array that the neural network can understand.

 

img_array = np.expand_dims(img_array, axis=0)
#Adds a batch dimension because the model expects input as a group of images, even when predicting one image.
#(224,224,3)
#(1,224,224,3)
#1 image
#224 height
#224 width
#3 color channels


prediction = model.predict(img_array)
#Feeds the image through ResNet50 and gets the probability scores for each class.

classes = ["Cat","Dog"]
#Creates a list matching the model's output positions with class names., index 0 ->cat 

print(classes[np.argmax(prediction)])
