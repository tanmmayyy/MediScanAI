# fix_lung_model.py
import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import h5py
import json
import tf_keras as keras
from tf_keras.applications import VGG16

def build_lung_model():
    base_model = VGG16(weights=None, include_top=False, input_shape=(224, 224, 3))
    base_model.trainable = False
    model = keras.Sequential([
        base_model,
        keras.layers.Flatten(),
        keras.layers.Dense(256, activation='relu'),
        keras.layers.Dropout(0.5),
        keras.layers.Dense(3, activation='softmax')
    ])
    return model

model = build_lung_model()
model.load_weights("model/lung_cancer_vgg16_model.keras", by_name=True, skip_mismatch=True)
model.save("model/lung_fixed.h5")
print("✅ Lung model fixed and saved!")