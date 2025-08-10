import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
except Exception as e:
    tf = None
    print("TensorFlow not available. To run the image model, install TensorFlow or use Google Colab.")

# -------------------------
# 1) Symptom-based model
# -------------------------
np.random.seed(42)

symptom_data = np.random.randint(0, 2, size=(100, 10))
disease_labels = np.random.choice(['cancer', 'diabetes', 'cardio', 'none'], size=100)

encoder = LabelEncoder()
y = encoder.fit_transform(disease_labels)

X_train, X_test, y_train, y_test = train_test_split(symptom_data, y, test_size=0.2, random_state=42)

model_symptoms = LogisticRegression(max_iter=1000)
model_symptoms.fit(X_train, y_train)

# -------------------------
# 2) Tiny CNN image model (optional)
# -------------------------
if tf is not None:
    image_data = np.random.rand(100, 64, 64, 1).astype('float32')
    image_labels = np.random.randint(0, 2, size=(100,))

    model_images = Sequential([
        Conv2D(16, (3, 3), activation='relu', input_shape=(64, 64, 1)),
        MaxPooling2D((2, 2)),
        Conv2D(32, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(64, activation='relu'),
        Dense(1, activation='sigmoid')
    ])

    model_images.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    model_images.fit(image_data, image_labels, epochs=2, batch_size=16, verbose=1)
else:
    image_data = None
    model_images = None

# -------------------------
# 3) Demo predictions + plotting
# -------------------------
test_symptoms = np.array([[1, 0, 1, 0, 0, 1, 0, 1, 0, 1]])
predicted_disease = encoder.inverse_transform(model_symptoms.predict(test_symptoms))
print(f"🔎 Based on symptoms, predicted disease: {predicted_disease[0]}")

if image_data is not None and model_images is not None:
    sample_image = image_data[0].reshape(64, 64)
    plt.imshow(sample_image, cmap='gray')
    plt.title('📷 Simulated X-ray/MRI Image')
    plt.axis('off')
    plt.show()

    image_prediction = model_images.predict(image_data[0:1])[0][0]
    diagnosis = "Abnormal (Possible Disease)" if image_prediction > 0.5 else "Normal"
    print(f"📊 Image diagnosis: {diagnosis} (Confidence: {image_prediction:.2f})")
else:
    print("Image model not available — install TensorFlow or run this in Google Colab to see image demo.")
