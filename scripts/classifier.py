import cv2
import numpy as np 
import matplotlib.pyplot as plt
import tensorflow.keras as keras  
import tensorflow.keras.layers as layers
from tensorflow.keras.datasets import mnist 
from tensorflow.keras.utils import to_categorical

class image_classifier:
    def __init__(self, input_shape=(28, 28, 1), num_classes=10):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model = None 
    
    def load_and_preprocess_data(self):   
        #load dataset
        (x_train, y_train), (x_test, y_test) = mnist.load_data()
        #preprocess data
        x_train = x_train.reshape(-1,28,28,1).astype('float32') / 255.0 
        x_test = x_test.reshape(-1,28,28,1).astype('float32') / 255.0  
        # convert labels to one-hot encoding
        y_train = to_categorical(y_train, self.num_classes)
        y_test = to_categorical(y_test, self.num_classes) 
        return x_train, y_train, x_test, y_test
    
    def build_model(self): 

        data_augmentation = keras.Sequential([
            layers.RandomRotation(0.1),          # rotate ±10%
            layers.RandomTranslation(0.1, 0.1),  # shift height & width
            layers.RandomZoom(0.1),              # zoom in/out
        ])

        model = keras.Sequential([
            keras.Input(shape=self.input_shape),
            data_augmentation,
            layers.Conv2D(32, (3, 3), padding="same"),
            layers.BatchNormalization(),
            layers.Activation('relu'),
            layers.MaxPooling2D((2, 2)),

            layers.Conv2D(64, (3, 3), padding="same"),
            layers.BatchNormalization(),
            layers.Activation('relu'),
            layers.MaxPooling2D((2, 2)), 

            layers.Conv2D(128, (3, 3), padding="same"),
            layers.BatchNormalization(),
            layers.Activation('relu'),
            layers.MaxPooling2D((2, 2)),

            layers.Flatten(),

            layers.Dense(128),
            layers.Activation('relu'), 
            layers.Dropout(0.3),

            layers.Dense(self.num_classes, activation='softmax')
        ])

        model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        self.model = model  
    
    def train(self,x_train, y_train, epochs=20, batch_size=128):  

        callbacks = [
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=3,
                verbose=1
            ),
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=7,
                restore_best_weights=True
            )
        ]
        history =self.model.fit(x_train, y_train, validation_split=0.1, epochs=epochs, batch_size=batch_size, callbacks=callbacks)  
        return history
    
    def evaluate(self, x_test, y_test):
        loss, accuracy = self.model.evaluate(x_test, y_test)
        print(f'Test Loss: {loss:.4f}, Test Accuracy: {accuracy:.4f}') 
        return loss, accuracy  
    
    def save_model(self, file_path):
        self.model.save(file_path)
    
    def plot_training_history(self, history):

        # Accuracy Plot
        plt.figure()
        plt.plot(history.history['accuracy'])
        plt.plot(history.history['val_accuracy'])
        plt.title('Model Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend(['Train', 'Validation']) 
        plt.savefig('../plots/accuracy_plot.png')
        plt.close()

        # Loss Plot
        plt.figure()
        plt.plot(history.history['loss'])
        plt.plot(history.history['val_loss'])
        plt.title('Model Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend(['Train', 'Validation']) 
        plt.savefig('../plots/loss_plot.png')
        plt.close()


if __name__ == "__main__":    
    classifier = image_classifier() 
    x_train, y_train, x_test, y_test = classifier.load_and_preprocess_data()
    classifier.build_model()
    history = classifier.train(x_train, y_train)
    classifier.plot_training_history(history)
    classifier.evaluate(x_test, y_test) 
    classifier.save_model('../model/mnist_cnn_model.h5')