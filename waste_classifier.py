import os
import numpy as np
import tensorflow as tf
# We will use OpenCV for camera functionality
import cv2 
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.applications import EfficientNetB5
from tensorflow.keras.preprocessing import image
from PIL import Image

# --- Configuration ---
WEIGHTS_FILE = 'waste_classification_model_weights_Enet.weights.h5'
IMG_SIZE = 456  # EfficientNetB5 requires an input size of 456x456
NUM_CLASSES = 1 # We are doing binary classification (1 output node with sigmoid)
CLASS_NAMES = ['Non-Biodegradable', 'Biodegradable'] # 0 = Non-Biodegradable, 1 = Biodegradable
# Assuming 0-49% is Non-Bio, 50-100% is Bio. The threshold can be adjusted.
PREDICTION_THRESHOLD = 0.5


def build_and_load_model():
    """
    Builds the EfficientNetB5 model architecture and loads the saved weights.
    
    The architecture defined here must match the one used during training in Colab.
    We assume the training involved fine-tuning the base model with a custom top layer.
    """
    if not os.path.exists(WEIGHTS_FILE):
        # This is critical. Make sure your model file is in the same directory.
        raise FileNotFoundError(
            f"Error: Model weights file '{WEIGHTS_FILE}' not found. "
            "Please ensure the file is in the same directory as this script."
        )

    print("Building model architecture...")
    # 1. Load the pre-trained EfficientNetB5 base model (excluding the classification top)
    # We specify include_top=False to attach our own classification head.
    base_model = EfficientNetB5(
        weights='imagenet',          # Use ImageNet weights for transfer learning
        include_top=False,           # Exclude the default classification layers
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )

    # 2. Freeze the base model layers (to match typical transfer learning)
    base_model.trainable = False

    # 3. Define the custom classification head
    model = Sequential([
        base_model,
        GlobalAveragePooling2D(name='avg_pool'),
        # Single output unit with sigmoid activation for binary classification
        Dense(NUM_CLASSES, activation='sigmoid', name='output_layer') 
    ])

    # 4. Compile the model (required before loading weights)
    model.compile(
        optimizer='adam', 
        loss='binary_crossentropy', 
        metrics=['accuracy']
    )

    # 5. Load the custom trained weights
    print(f"Loading weights from {WEIGHTS_FILE}...")
    try:
        model.load_weights(WEIGHTS_FILE)
        print("Model and weights loaded successfully.")
        return model
    except Exception as e:
        print(f"Error loading weights. Ensure the model architecture exactly matches the weights file.")
        print(f"Detailed error: {e}")
        return None

def preprocess_frame(frame):
    """
    Takes a raw OpenCV frame (numpy array) and prepares it for model inference.
    """
    # Convert color from BGR (OpenCV default) to RGB (Keras/TF default)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Resize the frame to the required input size (456x456 for EfficientNetB5)
    img = Image.fromarray(rgb_frame)
    img = img.resize((IMG_SIZE, IMG_SIZE))
    
    # Convert back to array and expand dimensions for batch size (1)
    img_array = tf.keras.utils.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) 
    
    # EfficientNet handles internal normalization, so we keep pixel values [0-255]
    return img_array

def classify_frame(model, frame):
    """
    Runs inference on a single frame and returns the predicted class and confidence.
    """
    # Preprocess the image
    input_tensor = preprocess_frame(frame)
    
    # Predict the probability (verbose=0 suppresses prediction progress bar)
    predictions = model.predict(input_tensor, verbose=0)
    
    # The output is a single probability 'p' that the item is 'Biodegradable'
    probability = predictions[0][0]
    
    # Determine the class based on the threshold
    if probability >= PREDICTION_THRESHOLD:
        predicted_index = 1 # Biodegradable
    else:
        predicted_index = 0 # Non-Biodegradable
    
    predicted_class = CLASS_NAMES[predicted_index]
    
    # Calculate confidence for display
    confidence = probability if predicted_index == 1 else (1.0 - probability)
    
    return predicted_class, confidence

def main():
    """
    Main execution function. Sets up the model and the camera loop.
    """
    # 1. Load the model
    model = build_and_load_model()
    
    if model is None:
        return

    # 2. Setup Camera
    # 0 specifies the default camera (usually the laptop's built-in webcam)
    cap = cv2.VideoCapture(0) 

    if not cap.isOpened():
        print("Error: Could not open video stream. Check camera permissions and device index.")
        return

    # Main loop for real-time classification
    print("\n--- STARTING LIVE CLASSIFICATION (Press 'q' to quit) ---")
    while(True):
        # Capture frame-by-frame
        ret, frame = cap.read()

        if ret:
            # Run classification on the current frame
            predicted_class, confidence = classify_frame(model, frame)
            
            # Prepare result text for display
            display_text = f"{predicted_class} ({confidence * 100:.2f}%)"
            
            # Determine color: Green for Biodegradable, Red for Non-Bio (BGR format)
            color = (0, 255, 0) if predicted_class == 'Biodegradable' else (0, 0, 255)
            
            # Display the result on the video feed
            cv2.putText(
                frame, 
                display_text, 
                (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                1, 
                color, 
                2, 
                cv2.LINE_AA
            )
            
            # Display the resulting frame in a separate window
            cv2.imshow('Waste Classifier - Point Waste at Camera', frame)

            # Break the loop on 'q' key press
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        else:
            print("Can't receive frame (stream end?). Exiting ...")
            break

    # When everything done, release the capture and close windows
    cap.release()
    cv2.destroyAllWindows()
    print("\n--- LIVE CLASSIFICATION STOPPED ---")
    
    # Print bin guidance to the console for the last detected item
    if 'predicted_class' in locals():
        if predicted_class == 'Biodegradable':
                print("Guidance for the last detected item: This item should go into the **Compost/Organic** bin.")
        else:
                print("Guidance for the last detected item: This item should go into the **Recycling/Landfill** bin.")
    else:
            print("No frame was successfully processed.")


if __name__ == "__main__":
    # Suppress TensorFlow warnings to keep the console clean
    tf.get_logger().setLevel('ERROR')
    main()