import numpy as np
from tensorflow import keras
import tensorflow as tf
from fastapi import FastAPI, UploadFile, File
from io import BytesIO
from PIL import Image
import python_multipart

# Intialise Variables
IMAGE_HEIGHT = 200
IMAGE_WIDTH = 200
IMAGE_CHANNELS = 1

# Initialise Models
app = FastAPI(title="ASL Classifier API")
model = keras.models.load_model("asl_cnn_model.keras") #Our pretrained model
labels = np.load("asl_labels.npy")

# Image Preprocessing - the same as was done during training to ensure inputs are the same
def preprocess_image(image_bytes):
    img = Image.open(BytesIO(image_bytes)) 
    
    arr = np.array(img)
    arr = tf.image.rgb_to_grayscale(arr) #Grayscale is used as there is no reliance on color when classifying hand signs. We only need to be able to detect edges
    arr = tf.image.resize(arr, (IMAGE_HEIGHT, IMAGE_WIDTH)) #Resize image to standard size
    arr = arr / 255.0 #Rescale pixel values between 0-1
    return arr

# Endpoints
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    bytes = await file.read() #Read uploaded image
    img = preprocess_image(bytes) #Preprocess image so model recieves same input as during training

    img = tf.expand_dims(img, axis=0) #Adds an additional dimension as keras model expects batch inputs rather than a single image 
    pred = model.predict(img) #Make prediction with pretrained model 
    
    pred_class = int(np.argmax(pred, axis=1)[0]) #Gets class from prediction
    label = str(labels[pred_class]) #Maps class to predefined labels
    pred_conf = float(np.max(pred, axis=1)[0]) #The models internal estimate on how accurate the prediction is
    
    #The API returns a standard prediction object back to the user
    return {
      "file": file.filename,
      "prediction": label,
      "confidence": pred_conf
    }

