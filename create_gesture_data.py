import cv2
import numpy as np
import os

background = None
accumulated_weight = 0.5

# Defining the Region of Interest (ROI)
ROI_top = 100
ROI_bottom = 300
ROI_right = 150
ROI_left = 350

# Using raw string (r"") for robust path handling
train_dir = r"C:\Users\M U N P SAKETH\OneDrive\Documents\Sign-Language-Detection-master (1)\Sign-Language-Detection-master\gestures\train"
test_dir = r"C:\Users\M U N P SAKETH\OneDrive\Documents\Sign-Language-Detection-master (1)\Sign-Language-Detection-master\gestures\test"
os.makedirs(train_dir, exist_ok=True)
os.makedirs(test_dir, exist_ok=True)

# Create subdirectories for classes 1 through 10
for i in range(1, 11):
    os.makedirs(os.path.join(train_dir, str(i)), exist_ok=True)
    os.makedirs(os.path.join(test_dir, str(i)), exist_ok=True)

# Function to calculate the running average of the background
def cal_accum_avg(frame, accumulated_weight):
    global background
    if background is None:
        background = frame.copy().astype("float")
        return None
    cv2.accumulateWeighted(frame, background, accumulated_weight)

# Function to segment the hand using background subtraction
def segment_hand(frame, threshold=25):
    global background
    diff = cv2.absdiff(background.astype("uint8"), frame)
    _, thresholded = cv2.threshold(diff, threshold, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresholded.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if len(contours) == 0:
        return None
    else:
        hand_segment_max_cont = max(contours, key=cv2.contourArea)
        return (thresholded, hand_segment_max_cont)

# =========================================================================
# MODIFIED: Webcam initialization using DirectShow API
# =========================================================================
# Try index 0 with the DirectShow backend
cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)

# Robust check for camera failure and trying alternative indices
if not cam.isOpened():
    print("Webcam (index 0 with DirectShow) failed to open. Trying standard index 1...")
    cam = cv2.VideoCapture(1)
    if not cam.isOpened():
        print("Webcam (index 1) failed to open. Trying standard index -1...")
        cam = cv2.VideoCapture(-1)
        if not cam.isOpened():
            raise IOError("\n\n!! FAILED TO OPEN WEBCAM !!\nEnsure no other application is using the camera and check your camera index.\n")
# =========================================================================

num_frames = 0
element = 1  # Start with class 1 (folder '1')
num_imgs_taken = 0

while True:
    ret, frame = cam.read()
    if not ret:
        print("Failed to grab frame. Camera disconnected or error.")
        break
        
    frame = cv2.flip(frame, 1)
    frame_copy = frame.copy()
    
    # Extract the Region of Interest (ROI)
    roi = frame[ROI_top:ROI_bottom, ROI_right:ROI_left]
    gray_frame = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray_frame = cv2.GaussianBlur(gray_frame, (9, 9), 0)

    if num_frames < 60:
        # Phase 1: Background Calibration
        cal_accum_avg(gray_frame, accumulated_weight)
        if num_frames <= 59:
            cv2.putText(frame_copy, "FETCHING BACKGROUND...PLEASE WAIT", (80, 400), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 2)
    
    elif num_frames <= 300:
        # Phase 2: Training Data Collection (Images 0 to 199)
        hand = segment_hand(gray_frame)
        cv2.putText(frame_copy, "Adjust hand...Gesture for " + str(element), (200, 400), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
        
        if hand is not None:
            thresholded, hand_segment = hand
            # Draw contour relative to the whole frame
            cv2.drawContours(frame_copy, [hand_segment + (ROI_right, ROI_top)], -1, (255, 0, 0), 1)
            cv2.putText(frame_copy, str(num_imgs_taken) + "/200 For " + str(element), (70, 45), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
            cv2.imshow("Thresholded Hand Image", thresholded)
            
            if num_imgs_taken < 200:
                img_name = f"{train_dir}/{element}/gesture_{num_imgs_taken}.jpg"
                cv2.imwrite(img_name, thresholded)
                num_imgs_taken += 1
                
    else:
        # Phase 3: Testing Data Collection (Images 200 to 399)
        hand = segment_hand(gray_frame)
        
        if hand is not None:
            thresholded, hand_segment = hand
            # Draw contour relative to the whole frame
            cv2.drawContours(frame_copy, [hand_segment + (ROI_right, ROI_top)], -1, (255, 0, 0), 1)
            cv2.putText(frame_copy, str(num_imgs_taken-200) + "/200 For " + str(element), (70, 45), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

            if num_imgs_taken < 400:
                img_name = f"{test_dir}/{element}/gesture_{num_imgs_taken - 200}.jpg"
                cv2.imwrite(img_name, thresholded)
                num_imgs_taken += 1
            
    # Draw the ROI rectangle on the frame copy
    cv2.rectangle(frame_copy, (ROI_left, ROI_top), (ROI_right, ROI_bottom), (0, 255, 0), 5)
    num_frames += 1
    cv2.imshow("Sign Detection", frame_copy)

    k = cv2.waitKey(1) & 0xFF
    
    # Logic to switch to the next gesture or exit
    if k == 27 or num_imgs_taken >= 400:
        if num_imgs_taken >= 400:
            element += 1  # Move to the next gesture class
            num_imgs_taken = 0
            num_frames = 0
            background = None # Reset background model for the new gesture
            if element > 10:
                break # All 10 classes collected
        else:
            break # Exit on ESC key press

# Cleanup
cam.release()
cv2.destroyAllWindows()