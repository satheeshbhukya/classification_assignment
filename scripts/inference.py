import cv2 
import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow.keras as keras


def predict_image(image_path, model, save_folder):
    
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    img_resized = cv2.resize(img, (28, 28))
    img_normalized = img_resized.astype("float32") / 255.0
    img_input = img_normalized.reshape(1, 28, 28, 1)

    prediction = model.predict(img_input, verbose=0)
    predicted_label = np.argmax(prediction)
    confidence = np.max(prediction)

    plt.figure()
    plt.imshow(img_normalized, cmap="gray")
    plt.title(f"Predicted: {predicted_label} | Confidence: {confidence:.4f}")
    plt.axis("off")

    save_path = os.path.join(
        save_folder,
        f"prediction_{predicted_label}_conf_{confidence:.4f}.png"
    )

    plt.savefig(save_path)
    plt.close()

if __name__ == "__main__": 

    model_path = "../model/mnist_cnn_model.h5"
    save_folder = "../inference_results"  
    sample_digits = "../sample_data"

    os.makedirs(save_folder, exist_ok=True)

    model = keras.models.load_model(model_path)

    for file in os.listdir(sample_digits):
        if file:
            image_path = os.path.join(sample_digits, file)
            predict_image(image_path, model, save_folder)
