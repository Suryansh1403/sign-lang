import numpy as np
import pickle
import cv2, os
from glob import glob
from keras import optimizers
from keras.models import Sequential
from keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPooling2D
from keras.utils import to_categorical
from keras.callbacks import ModelCheckpoint
from keras import backend as K
from sklearn.model_selection import train_test_split

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

def get_image_size():
	img = cv2.imread('data/A/0.jpg', 0)
	return img.shape

def get_classes():
	"""Get list of class folders (A-Z)"""
	folders = sorted(glob('data/*'))
	return [os.path.basename(f) for f in folders]

image_x, image_y = get_image_size()

def load_data(images_per_class=600):
	"""Load images from data folder
	
	Args:
		images_per_class: Number of images to load per class (default: 600)
	"""
	print(f"Loading {images_per_class} images per class from data folder...")
	images = []
	labels = []
	
	classes = get_classes()
	print(f"Found classes: {classes}")
	
	# Create mapping from letter to number
	class_to_num = {cls: idx for idx, cls in enumerate(classes)}
	
	for class_name in classes:
		class_idx = class_to_num[class_name]
		class_folder = os.path.join('data', class_name)
		image_files = glob(os.path.join(class_folder, '*.jpg'))
		
		# Limit to specified number of images
		image_files = image_files[:images_per_class]
		
		print(f"Loading {len(image_files)} images for class {class_name} (index {class_idx})")
		
		for img_file in image_files:
			img = cv2.imread(img_file, 0)  # Read as grayscale
			if img is not None:
				images.append(img)
				labels.append(class_idx)
	
	images = np.array(images, dtype=np.float32)
	labels = np.array(labels, dtype=np.int32)
	
	print(f"\nTotal images loaded: {len(images)}")
	print(f"Image shape: {images[0].shape}")
	print(f"Number of classes: {len(classes)}")
	
	return images, labels, len(classes)

def cnn_model(num_classes):
	"""Create CNN model for alphabet recognition"""
	model = Sequential()
	
	# First convolutional block
	model.add(Conv2D(32, (3,3), input_shape=(image_x, image_y, 1), activation='relu'))
	model.add(MaxPooling2D(pool_size=(2, 2)))
	
	# Second convolutional block
	model.add(Conv2D(64, (3,3), activation='relu'))
	model.add(MaxPooling2D(pool_size=(2, 2)))
	
	# Third convolutional block
	model.add(Conv2D(128, (3,3), activation='relu'))
	model.add(MaxPooling2D(pool_size=(2, 2)))
	
	# Fourth convolutional block
	model.add(Conv2D(256, (3,3), activation='relu'))
	model.add(MaxPooling2D(pool_size=(2, 2)))
	
	# Flatten and dense layers
	model.add(Flatten())
	model.add(Dense(512, activation='relu'))
	model.add(Dropout(0.5))
	model.add(Dense(256, activation='relu'))
	model.add(Dropout(0.4))
	model.add(Dense(num_classes, activation='softmax'))
	
	# Compile model
	adam = optimizers.Adam(learning_rate=0.001)
	model.compile(loss='categorical_crossentropy', optimizer=adam, metrics=['accuracy'])
	
	# Checkpoint to save best model
	filepath = "cnn_alphabet_model.keras"
	checkpoint = ModelCheckpoint(filepath, monitor='val_accuracy', verbose=1, 
								  save_best_only=True, mode='max')
	callbacks_list = [checkpoint]
	
	return model, callbacks_list

def train():
	# Load data
	images, labels, num_classes = load_data()
	
	# Split into train and validation sets
	train_images, val_images, train_labels, val_labels = train_test_split(
		images, labels, test_size=0.2, random_state=42, stratify=labels
	)
	
	print(f"\nTraining set: {len(train_images)} images")
	print(f"Validation set: {len(val_images)} images")
	
	# Normalize pixel values to [0, 1]
	train_images = train_images / 255.0
	val_images = val_images / 255.0
	
	# Reshape for CNN (add channel dimension)
	train_images = np.reshape(train_images, (train_images.shape[0], image_x, image_y, 1))
	val_images = np.reshape(val_images, (val_images.shape[0], image_x, image_y, 1))
	
	# Convert labels to categorical
	train_labels = to_categorical(train_labels, num_classes=num_classes)
	val_labels = to_categorical(val_labels, num_classes=num_classes)
	
	print(f"Train images shape: {train_images.shape}")
	print(f"Train labels shape: {train_labels.shape}")
	
	# Create and train model
	model, callbacks_list = cnn_model(num_classes)
	model.summary()
	
	print("\nStarting training...")
	history = model.fit(
		train_images, train_labels, 
		validation_data=(val_images, val_labels), 
		epochs=5, 
		batch_size=64, 
		callbacks=callbacks_list,
		verbose=1
	)
	
	# Evaluate model
	scores = model.evaluate(val_images, val_labels, verbose=0)
	print("\n" + "="*50)
	print(f"Final Validation Accuracy: {scores[1]*100:.2f}%")
	print(f"Final Validation Loss: {scores[0]:.4f}")
	print(f"CNN Error: {100-scores[1]*100:.2f}%")
	print("="*50)
	
	# Save training history
	with open("alphabet_training_history.pkl", "wb") as f:
		pickle.dump(history.history, f)
	print("\nTraining history saved to 'alphabet_training_history.pkl'")
	print("Model saved to 'cnn_alphabet_model.keras'")

if __name__ == "__main__":
	train()
	K.clear_session()

