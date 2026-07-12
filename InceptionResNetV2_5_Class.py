import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.layers import Multiply
from tensorflow.keras import backend as K
from tensorflow.keras.layers import Lambda
from tensorflow.keras.applications import InceptionResNetV2, EfficientNetB4, ResNet50
import tensorflow_addons as tfa
import cv2
import numpy as np

import json
import pickle

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score, roc_curve, auc, precision_recall_fscore_support

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import applications, layers
from tensorflow.keras.models import Sequential, load_model, Model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, GlobalAveragePooling2D, Flatten, Dense, Dropout, Input, Concatenate, BatchNormalization
from tensorflow.keras.preprocessing import image
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from math import ceil

import os
import warnings
warnings.filterwarnings('ignore')

import seaborn as sns
from sklearn.preprocessing import label_binarize
from itertools import cycle


# Load datasets and metadata
labels_train = pd.read_csv("/mnt/c/Users/lachl/Desktop/Masters/Skin_Lesion_Datasets/2019_SLICE_3D_PAD_UFES_20_Combined/ISIC_2019_2024_and_PAD_UFES_20_Combined_Dataset/Augmented_Train/ROI_Mixed_500pcnt/original_plus_ROI_Mix_400/5_Class_Train_500_ROI_Mix_Aug_and_Original_Metdata_with_Subdirs_for_WSL.csv")

labels_val = pd.read_csv("/mnt/c/Users/lachl/Desktop/Masters/Skin_Lesion_Datasets/2019_SLICE_3D_PAD_UFES_20_Combined/ISIC_2019_2024_and_PAD_UFES_20_Combined_Dataset/Val/5_Class_Validation_Metdata_with_subdirs_for_WSL.csv")


labels_test = pd.read_csv("/mnt/c/Users/lachl/Desktop/Masters/Skin_Lesion_Datasets/2019_SLICE_3D_PAD_UFES_20_Combined/ISIC_2019_2024_and_PAD_UFES_20_Combined_Dataset/Test/5_Class_Test_Metdata_with_long_subdirs_for_WSL.csv")


# Display first 5 records of training labels
labels_train.head()

# Add '.jpg' extension to each id
def to_jpg(image):
    return image + ".jpg"

labels_train['image'] = labels_train['image'].apply(to_jpg) # add ".jpg" to the end of the filename of each image in the metadat .csv file in order to find the images in the directory.
labels_val['image'] = labels_val['image'].apply(to_jpg)
labels_test['image'] = labels_test['image'].apply(to_jpg)



##############################################################################################################################################################

# Focal Loss Definition
import tensorflow_addons as tfa

# Gamma and Alpha calculated from "Gamma_Alpha_Calculator" script based on class imbalance

def categorical_focal_loss(alpha, gamma=2.0):
    """
    Custom focal loss function that supports per-class alpha weighting.
    Args:
        alpha: Tensor of shape (num_classes,) giving weight to each class.
        gamma: Focusing parameter.
    Returns:
        A callable loss function.
    """
    alpha = tf.constant(alpha, dtype=tf.float32)

    def focal_loss_fixed(y_true, y_pred):
        epsilon = tf.keras.backend.epsilon()
        y_pred = tf.clip_by_value(y_pred, epsilon, 1. - epsilon)

        cross_entropy = -y_true * tf.math.log(y_pred)
        weight = alpha * tf.pow(1 - y_pred, gamma)
        loss = weight * cross_entropy
        return tf.reduce_sum(loss, axis=1)

    return focal_loss_fixed

# Match class order ['BCC', 'BEN', 'BKL', 'MEL', 'NV']
alpha_vector = [0.2353, 0.0588, 0.2353, 0.2353, 0.2353]

focal_loss = categorical_focal_loss(alpha=alpha_vector, gamma=2.0)

print("🔎 Alpha values (per class):", alpha_vector)
print("🎯 Gamma value:", 2.0)



# gamma focuses learning on hard examples.
# alpha basalnces importance of positive/negative classes.
# Used instead of class weighting, not together.



# Color Normalization (Reinhard's method simplified)
def color_constancy(img):
    img = (img * 255).astype(np.uint8)  # 🔧 Convert to uint8 before OpenCV ops
    img_lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(img_lab)
    l = cv2.equalizeHist(l)
    normalized = cv2.merge((l, a, b))
    return cv2.cvtColor(normalized, cv2.COLOR_LAB2RGB) / 255.0  # 🔁 Back to float32 scale
# Applies illumination-invariant preprocessing - useful for dermoscopy images.
# Use it in all phases (train, val and test) for consistency.

# Wrapping it with rescaling
def preprocess_input(image):
    image = color_constancy(image)
    return image / 255.0  # Apply color normalization + rescaling


# Pre-processing using tensorflow function to be called in image generators later on
gen = ImageDataGenerator(preprocessing_function=preprocess_input)


###############################################################################################################################################################



train_generator = gen.flow_from_dataframe(
    labels_train,  # dataframe
    directory=None, # Use image file paths in label files.
    x_col='image',
    y_col='label',
    color_mode="rgb",
    target_size=(331, 331),  # image height , image width
    class_mode="categorical",
    batch_size=32,
    shuffle=True,
    seed=42,
)


print("Train classes:", train_generator.class_indices)
print("Train samples:", train_generator.samples)


validation_generator = gen.flow_from_dataframe(
    labels_val,  # dataframe
    directory=None, # Use image file paths in label files.
    x_col='image',
    y_col='label',
    color_mode="rgb",
    target_size=(331, 331),  # image height , image width
    class_mode="categorical",
    batch_size=32,
    shuffle=True,
    seed=42,
)

val_steps = max(1, validation_generator.n // validation_generator.batch_size)


test_generator = gen.flow_from_dataframe(
    labels_test,  # dataframe
    directory=None, # Use image file paths in label files.
    x_col='image',
    y_col='label',
    color_mode="rgb",
    target_size=(331, 331),  # image height , image width
    class_mode="categorical",
    batch_size=32,
    shuffle=True,
    seed=42,
)

# Dynamically infer the number of classes using:
#num_classes = train_generator.num_classes

# then "Dense(num_classes, activation='softmax')" later on




###############################################################################################################################################################


# Building the InceptionResNetV2 model
# load the InceptionResNetV2 architecture with imagenet weights as base
base_model = tf.keras.applications.InceptionResNetV2(
    include_top=False,
    weights='imagenet',
    input_shape=(331, 331, 3)
)

base_model.trainable = False

# Build the model and pass an input with a defined shape
# so the model can infer the shapes of all the layers
input_tensor = tf.keras.Input(shape=(331, 331, 3))
output_tensor = base_model(input_tensor)

# Now build the rest of the model
model = tf.keras.Sequential([
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dense(512, activation='relu'),
    tf.keras.layers.Dense(256, activation='relu'),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(5, activation='softmax') #Dense(num_classes, activation='softmax')
])

# Compile the model
model.compile(optimizer='Adam', loss=focal_loss, metrics=['accuracy'])

# Summary
model.summary()


###############################################################################################################################################################


# Path where to save the model after each epoch
checkpoint_filepath = "/mnt/c/Users/lachl/Desktop/Masters/Shared_WSL_Folder/InceptionResNetV2_5_Class_ROI_Mix/Network_Results/Checkpoints"

checkpoint_cb = tf.keras.callbacks.ModelCheckpoint(
    filepath=checkpoint_filepath + "/InceptionResNetV2_5_class_Model_epoch_{epoch}.keras",
    save_best_only=False,
    verbose=1
)



# Calculate F1-Score after each epoch callback
class F1ScoreCallback(tf.keras.callbacks.Callback):
    def __init__(self, val_generator, val_steps):
        super().__init__()
        self.val_generator = val_generator
        self.val_steps = val_steps
        self.f1_scores = []

    def on_epoch_end(self, epoch, logs=None):
        # 🔁 Reset generator to start from beginning
        self.val_generator.reset()

        # Predict on validation data
        predictions = self.model.predict(self.val_generator, steps=self.val_steps, verbose=0)
        y_pred = np.argmax(predictions, axis=1)

        # True labels
        y_true = []
        for i in range(self.val_steps):
            _, labels = next(self.val_generator)
            y_true.extend(np.argmax(labels, axis=1))
        y_true = np.array(y_true)

        # F1-score
        f1 = f1_score(y_true, y_pred, average='weighted')
        self.f1_scores.append(f1)
        print(f"📊 Epoch {epoch + 1} F1-score (weighted): {f1:.4f}")



f1_callback = F1ScoreCallback(validation_generator, val_steps=val_steps)


# Train for a few epochs first (with frozen layers)
history = model.fit(train_generator,
                             validation_data=validation_generator,
                             epochs=25,
                             callbacks=[checkpoint_cb, f1_callback])



###############################################################################################################################################################


# Unfreeze for fine-tuning

def unfreeze_last_layers(model, num_layers_to_unfreeze):
    for layer in model.layers[:-num_layers_to_unfreeze]:
        layer.trainable = False
    for layer in model.layers[-num_layers_to_unfreeze:]:
        layer.trainable = True

# You can unfreeze the last N layers of each model. Here's a reasonable rule of thumb:
# Model | Total layers | Suggested layers to unfreeze
# ResNet50 | ~175 | Last 50
# EfficientNetB4 | ~470 | Last 50–100
# InceptionResNetV2 | ~780 | Last 100–200 (base_model)

unfreeze_last_layers(base_model, 150)

model.compile(optimizer=tf.keras.optimizers.Adam(1e-5), loss=focal_loss, metrics=['accuracy'])


early_stop = EarlyStopping(
    monitor='val_loss',  # or 'val_accuracy'
    patience=7,          # Stop if no improvement for 5 epochs
    restore_best_weights=True,
    verbose=1
)


checkpoint_filepath_2 = "/mnt/c/Users/lachl/Desktop/Masters/Shared_WSL_Folder/InceptionResNetV2_5_Class_ROI_Mix/Network_Results/Fine_Tuned_Checkpoints"

checkpoint_cb_2 = tf.keras.callbacks.ModelCheckpoint(
    filepath=checkpoint_filepath_2 + "/IncReNeV2_EffNeB4_ReNe50_ensemble_5_class_Model_epoch_{epoch}.keras",
    save_best_only=False,
    verbose=1
)


fine_tune_history = model.fit(train_generator,
                                       validation_data=validation_generator,
                                       epochs=25,
                                       callbacks=[checkpoint_cb_2, early_stop, f1_callback])




###############################################################################################################################################################

# Save model in h5 format
model.save("/mnt/c/Users/lachl/Desktop/Masters/Shared_WSL_Folder/InceptionResNetV2_5_Class_ROI_Mix/Network_Results/InceptionResNetV2_5class.h5")

# Save model in Keras format
model.save("/mnt/c/Users/lachl/Desktop/Masters/Shared_WSL_Folder/InceptionResNetV2_5_Class_ROI_Mix/Network_Results/InceptionResNetV2_5class.keras")

# Convert to .tflite
#converter = tf.lite.TFLiteConverter.from_keras_model(model)
#converter.experimental_enable_resource_variables = True
#converter.allow_custom_ops = True
#tflite_model = converter.convert()


#with open("/mnt/c/Users/lachl/Desktop/Masters/Shared_WSL_Folder/InceptionResNetV2_5_Class_ROI_Mix/Network_Results/InceptionResNetV2_5class.tflite", "wb") as f:

#    f.write(tflite_model)


###############################################################################################################################################################



# Combine histories from frozen + fine-tuned training (optional)
full_history = {
    'loss': history.history['loss'] + fine_tune_history.history['loss'],
    'val_loss': history.history['val_loss'] + fine_tune_history.history['val_loss'],
    'accuracy': history.history['accuracy'] + fine_tune_history.history['accuracy'],
    'val_accuracy': history.history['val_accuracy'] + fine_tune_history.history['val_accuracy'],
    'f1_score': f1_callback.f1_scores  # Only validation F1
}

# Save full history as JSON and pickle
with open("full_history.json", "w") as f:
    json.dump(full_history, f)

with open("full_history.pkl", "wb") as f:
    pickle.dump(full_history, f)

# Also export F1-score to CSV
import pandas as pd
f1_df = pd.DataFrame({
    'epoch': list(range(1, len(f1_callback.f1_scores) + 1)),
    'f1_score': f1_callback.f1_scores
})
f1_df.to_csv("F1_scores.csv", index=False)


# Plot
epochs_range = range(1, len(full_history['accuracy']) + 1)

plt.figure(figsize=(18, 12))
plt.rcParams['font.size'] = 13

# Accuracy
plt.subplot(3, 1, 1)
plt.plot(epochs_range, full_history['accuracy'], label='Train Accuracy')
plt.plot(epochs_range, full_history['val_accuracy'], label='Val Accuracy')
plt.legend(loc='lower right')
plt.title('Training and Validation Accuracy')

# Loss
plt.subplot(3, 1, 2)
plt.plot(epochs_range, full_history['loss'], label='Train Loss')
plt.plot(epochs_range, full_history['val_loss'], label='Val Loss')
plt.legend(loc='upper right')
plt.title('Training and Validation Loss')

# F1
plt.subplot(3, 1, 3)
plt.plot(epochs_range, full_history['f1_score'], label='Validation F1-score', color='green')
plt.legend(loc='lower right')
plt.title('Validation F1-score')

plt.xlabel('Epoch')
plt.tight_layout(pad=3.0)
plt.savefig("Ensemble_F1_Acc_Loss_Plot.png", dpi=300)
plt.show()


# Save the figure (WSL-compatible path)
save_path = "/mnt/c/Users/lachl/Desktop/Masters/Shared_WSL_Folder/InceptionResNetV2_5_Class_ROI_Mix/Network_Results/InceptionResNetV2_F1_Acc_Loss_Plot.png"
plt.savefig(save_path, dpi=300)
plt.show()

##############################################################################################################

# Save F1-scores to CSV
f1_df = pd.DataFrame({
    'epoch': list(epochs_range),
    'f1_score': full_history['f1_score']
})
f1_df.to_csv("/mnt/c/Users/lachl/Desktop/Masters/Shared_WSL_Folder/InceptionResNetV2_5_Class_ROI_Mix/Network_Results/F1_scores.csv", index=False)



###################### Test the model ########################

# Evaluate the model on the test data using `evaluate`
print("Evaluate on test data")
results = model.evaluate(test_generator, batch_size=32)
print("test loss, test acc:", results)



#######################################################################################################################################################################


# Final evaluation on the test set
predicted_probs = model.predict(test_generator)

# Get true and predicted labels
y_true = np.argmax(np.concatenate([test_generator[i][1] for i in range(len(test_generator))]), axis=1)
y_pred = np.argmax(predicted_probs, axis=1)


# Compute F1-score
f1 = f1_score(y_true, y_pred, average='weighted')
print(f"\n✅ Final F1-score on test set: {f1:.4f}")


# Class names from your dataset
class_names = test_generator.class_indices.keys()
n_classes = len(class_names)

# 1. Classification report (precision, recall, F1)
print("Classification Report:")
print(classification_report(y_true, y_pred, target_names=class_names))

# 2. Confusion matrix
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix')
plt.tight_layout()
plt.savefig("/mnt/c/Users/lachl/Desktop/Masters/Shared_WSL_Folder/InceptionResNetV2_5_Class_ROI_Mix/Network_Results/confusion_matrix.png")
plt.show()

# 3. ROC/AUC per class
y_true_bin = label_binarize(y_true, classes=range(n_classes))
fpr = dict()
tpr = dict()
roc_auc = dict()

for i in range(n_classes):
    fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], predicted_probs[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])

plt.figure(figsize=(10, 8))
colors = cycle(['aqua', 'darkorange', 'cornflowerblue', 'green', 'purple'])
for i, color in zip(range(n_classes), colors):
    plt.plot(fpr[i], tpr[i], color=color, lw=2,
             label=f'ROC curve of class {class_names[i]} (AUC = {roc_auc[i]:0.2f})')
plt.plot([0, 1], [0, 1], 'k--', lw=2)
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve for Each Class')
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("/mnt/c/Users/lachl/Desktop/Masters/Shared_WSL_Folder/InceptionResNetV2_5_Class_ROI_Mix/Network_Results/roc_auc_per_class.png")
plt.show()

# 4. Confidence histogram
confidences = np.max(predicted_probs, axis=1)
plt.figure(figsize=(8, 5))
plt.hist(confidences, bins=20, color='skyblue', edgecolor='black')
plt.xlabel('Prediction Confidence')
plt.ylabel('Number of Samples')
plt.title('Prediction Confidence Histogram')
plt.tight_layout()
plt.savefig("/mnt/c/Users/lachl/Desktop/Masters/Shared_WSL_Folder/InceptionResNetV2_5_Class_ROI_Mix/Network_Results/confidence_histogram.png")
plt.show()

