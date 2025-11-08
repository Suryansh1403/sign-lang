import cv2
import numpy as np
import tensorflow as tf
import os
import pyttsx3
import mediapipe as mp
from keras.models import load_model
from threading import Thread

# Initialize text-to-speech engine
engine = pyttsx3.init()
engine.setProperty('rate', 150)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# Load the alphabet CNN model
model = load_model('cnn_alphabet_model.keras')

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,  # Detect up to 2 hands
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)

# Letter mapping (A-Z)
LETTERS = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 
           'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z']

def get_image_size():
	img = cv2.imread('data/A/0.jpg', 0)
	return img.shape

image_x, image_y = get_image_size()
is_voice_on = True

def keras_process_image(img):
	"""Preprocess image for CNN prediction"""
	img = cv2.resize(img, (image_x, image_y))
	img = np.array(img, dtype=np.float32)
	img = img / 255.0  # Normalize to [0, 1]
	img = np.reshape(img, (1, image_x, image_y, 1))
	return img

def keras_predict(model, image):
	"""Predict gesture from image"""
	processed = keras_process_image(image)
	pred_probab = model.predict(processed, verbose=0)[0]
	pred_class = list(pred_probab).index(max(pred_probab))
	return max(pred_probab), pred_class

def get_letter_from_class(pred_class):
	"""Convert class index to letter"""
	if 0 <= pred_class < len(LETTERS):
		return LETTERS[pred_class]
	return ""

def extract_hand_roi(frame, hand_landmarks):
	"""Extract hand region of interest from frame using MediaPipe landmarks"""
	h, w, c = frame.shape
	
	# Get bounding box coordinates from landmarks
	x_coords = [lm.x for lm in hand_landmarks.landmark]
	y_coords = [lm.y for lm in hand_landmarks.landmark]
	
	# Convert normalized coordinates to pixel coordinates
	x_min = int(min(x_coords) * w)
	x_max = int(max(x_coords) * w)
	y_min = int(min(y_coords) * h)
	y_max = int(max(y_coords) * h)
	
	# Add padding around hand
	padding = 40
	x_min = max(0, x_min - padding)
	y_min = max(0, y_min - padding)
	x_max = min(w, x_max + padding)
	y_max = min(h, y_max + padding)
	
	# Extract ROI
	roi = frame[y_min:y_max, x_min:x_max]
	
	return roi, (x_min, y_min, x_max, y_max)

def create_threshold_from_roi(roi):
	"""Convert ROI to grayscale threshold image for CNN"""
	if roi.size == 0:
		return None
	
	# Convert to grayscale
	gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
	
	# Apply thresholding
	_, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
	
	return thresh

def say_text(text):
	"""Text-to-speech function"""
	if not is_voice_on:
		return
	while engine._inLoop:
		pass
	engine.say(text)
	engine.runAndWait()

def text_mode(cam):
	"""Main gesture recognition mode"""
	global is_voice_on
	text = ""
	word = ""
	sentence = ""
	count_same_frame = 0
	pred_probab = 0
	pred_class = -1
	hand_detected = False
	bbox = None
	thresh_display = np.zeros((200, 200), dtype=np.uint8)
	
	print("="*60)
	print("Alphabet Sign Language Recognition Started!")
	print("="*60)
	print("Controls:")
	print("  Q - Quit")
	print("  V - Toggle Voice (ON/OFF)")
	print("  SPACE - Add space to sentence")
	print("  BACKSPACE - Delete last character")
	print("  ENTER - Speak full sentence")
	print("  C - Clear all text")
	print("="*60)
	
	while True:
		ret, frame = cam.read()
		if not ret:
			break
		
		frame = cv2.resize(frame, (640, 480))
		frame = cv2.flip(frame, 1)
		
		# Convert to RGB for MediaPipe
		rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
		
		# Process with MediaPipe
		results = hands.process(rgb_frame)
		
		old_text = text
		hand_detected = False
		
		if results.multi_hand_landmarks:
			hand_detected = True
			
			for hand_landmarks in results.multi_hand_landmarks:
				# Draw hand landmarks
				mp_drawing.draw_landmarks(
					frame, 
					hand_landmarks, 
					mp_hands.HAND_CONNECTIONS,
					mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
					mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=2)
				)
				
				# Extract hand ROI
				roi, bbox = extract_hand_roi(frame, hand_landmarks)
				
				if roi.size > 0:
					# Create threshold image
					thresh = create_threshold_from_roi(roi)
					
					if thresh is not None:
						# Resize for display
						thresh_display = cv2.resize(thresh, (200, 200))
						
						# Predict gesture
						pred_probab, pred_class = keras_predict(model, thresh)
						
						if pred_probab > 0.70:  # 70% confidence threshold
							text = get_letter_from_class(pred_class)
							
							if old_text == text:
								count_same_frame += 1
							else:
								count_same_frame = 0
							
							# Add letter to word after stable detection
							if count_same_frame > 15:  # Stable for 15 frames
								if text != "" and (not word or text != word[-1]):
									Thread(target=say_text, args=(text,)).start()
									word = word + text
									sentence = sentence + text
								count_same_frame = 0
						else:
							text = ""
				
				# Draw bounding box
				if bbox:
					x_min, y_min, x_max, y_max = bbox
					cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
		else:
			# No hand detected
			if word != '':
				Thread(target=say_text, args=(word,)).start()
				word = ""
			text = ""
			count_same_frame = 0
		
		# Create display blackboard
		blackboard = np.zeros((480, 640, 3), dtype=np.uint8)
		
		# Title
		cv2.putText(blackboard, "Alphabet Sign Recognition", (120, 40), 
					cv2.FONT_HERSHEY_TRIPLEX, 1.2, (255, 165, 0), 2)
		
		# Debug info section
		cv2.putText(blackboard, "DEBUG INFO:", (30, 80), 
					cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255))
		cv2.putText(blackboard, f"Confidence: {pred_probab*100:.1f}%", (30, 105), 
					cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255))
		cv2.putText(blackboard, f"Class: {pred_class} ({text})", (30, 125), 
					cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255))
		cv2.putText(blackboard, f"Stable: {count_same_frame}/15", (30, 145), 
					cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255))
		
		# Hand detection status
		hand_status = "DETECTED" if hand_detected else "NOT DETECTED"
		hand_color = (0, 255, 0) if hand_detected else (0, 0, 255)
		cv2.putText(blackboard, f"Hand: {hand_status}", (30, 165), 
					cv2.FONT_HERSHEY_SIMPLEX, 0.5, hand_color)
		
		# Voice status
		if is_voice_on:
			cv2.putText(blackboard, "Voice: ON", (480, 85), 
						cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
		else:
			cv2.putText(blackboard, "Voice: OFF", (480, 85), 
						cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
		
		# Model info
		cv2.putText(blackboard, "CNN + MediaPipe", (460, 110), 
					cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200))
		
		# Current detection
		cv2.putText(blackboard, "Detected Letter:", (30, 210), 
					cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0))
		if text:
			cv2.putText(blackboard, text, (250, 210), 
						cv2.FONT_HERSHEY_TRIPLEX, 1.5, (0, 255, 0), 3)
		
		# Current word
		cv2.putText(blackboard, "Current Word:", (30, 260), 
					cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200))
		cv2.putText(blackboard, word, (30, 295), 
					cv2.FONT_HERSHEY_TRIPLEX, 1.2, (255, 255, 0), 2)
		
		# Sentence
		cv2.putText(blackboard, "Sentence:", (30, 340), 
					cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200))
		
		# Display sentence (handle long sentences)
		if len(sentence) > 35:
			display_sentence = "..." + sentence[-32:]
		else:
			display_sentence = sentence
		cv2.putText(blackboard, display_sentence, (30, 375), 
					cv2.FONT_HERSHEY_DUPLEX, 1, (255, 255, 255), 2)
		
		# Controls info at bottom
		cv2.putText(blackboard, "Q:Quit V:Voice SPC:Space BKSP:Del ENT:Speak C:Clear", 
					(20, 460), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150))
		
		# Combine camera feed and blackboard
		res = np.hstack((frame, blackboard))
		cv2.imshow("Alphabet Sign Language Recognition", res)
		
		# Show threshold image
		cv2.imshow("Hand Threshold", thresh_display)
		
		# Handle key presses
		keypress = cv2.waitKey(1) & 0xFF
		
		if keypress == ord('q'):
			break
		elif keypress == ord('v'):
			is_voice_on = not is_voice_on
		elif keypress == ord(' '):  # Space
			sentence = sentence + " "
			word = ""
		elif keypress == 8:  # Backspace
			sentence = sentence[:-1]
			word = ""
		elif keypress == 13:  # Enter
			if sentence:
				Thread(target=say_text, args=(sentence,)).start()
		elif keypress == ord('c'):  # Clear
			sentence = ""
			word = ""
			text = ""

def recognize():
	"""Main function to start recognition"""
	# Try camera 1 first (external), then camera 0 (built-in)
	cam = cv2.VideoCapture(1)
	if not cam.read()[0]:
		cam = cv2.VideoCapture(0)
	
	if not cam.isOpened():
		print("Error: Could not open camera")
		return
	
	print("Camera opened successfully!")
	
	try:
		text_mode(cam)
	finally:
		cam.release()
		cv2.destroyAllWindows()
		hands.close()
		print("\nRecognition ended. Goodbye!")

if __name__ == "__main__":
	# Warm up the model
	print("Loading alphabet CNN model...")
	dummy_input = np.zeros((128, 128), dtype=np.uint8)
	keras_predict(model, dummy_input)
	print("Model loaded successfully!")
	print(f"Recognizing {len(LETTERS)} letters: {', '.join(LETTERS)}")
	print("\nNo histogram setup required - using MediaPipe for hand detection!")
	
	# Start recognition
	recognize()
