import cv2
import mediapipe as mp
import time
import numpy as np
import subprocess
import datetime
from shapely import LineString
import math

class String:
    def __init__(self, A, B):
        self.A = A
        self.B = B
        self.last_hit = datetime.datetime.now()
        self.color = (0, 252, 255)
        self.hit_time = None

    def get_length(self):
        return round(np.linalg.norm(np.array(self.A) - np.array(self.B)))

Strings = []

start_time = time.monotonic()
timer = datetime.datetime.now()
screenshot_timer = None
cap = cv2.VideoCapture(0)
effect_index = 0

previously_pinched = False
taking_screenshot = False

previous_locations = {
    "Left": {},
    "Right": {}
}

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options = BaseOptions(model_asset_path="models/hand_landmarker.task"),
    running_mode = VisionRunningMode.VIDEO,
    num_hands = 2
)

landmarker = HandLandmarker.create_from_options(options)

while True:
    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.flip(frame, 1)
    background = cv2.imread("background.jpg")

    mp_image = mp.Image(
        image_format = mp.ImageFormat.SRGB,
        data = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    )

    timestamp_ms = int((time.monotonic()-start_time) * 1000)
    result = landmarker.detect_for_video(mp_image, timestamp_ms)

    height, width = frame.shape[:2]

    def draw_fingertips():
        for hand in result.hand_landmarks:
            for i in range(4, 21, 4):
                cv2.circle(frame, center=(landmark_to_point(hand[i]).astype(int)), radius = 5, color = (255, 255, 0), thickness=-1)

    def thumb_index_distance():
        for hand_index, hand in enumerate(result.hand_landmarks):
            cv2.line(frame, (landmark_to_point(hand[4]).astype(int)), (landmark_to_point(hand[8]).astype(int)), (0, 255, 0), 2)
            
            if result.handedness[hand_index][0].category_name == "Right": # Right hand detected
                distance = np.linalg.norm(np.array([landmark_to_point(hand[4]).astype(int)]) - np.array([landmark_to_point(hand[8]).astype(int)]))
                distance = max(0, distance-15)
                cv2.putText(frame, f"{round(distance)}", (int(hand[4].x * width)+10, int(hand[4].y * height)), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 0, 0))
            
            if result.handedness[hand_index][0].category_name == "Left": # Left hand detected
                distance = np.linalg.norm(np.array([landmark_to_point(hand[4]).astype(int)]) - np.array([landmark_to_point(hand[8]).astype(int)]))
                distance = max(0, distance-20)
                cv2.putText(frame, f"{round(distance)}", (int(hand[4].x * width)+10, int(hand[4].y * height)), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 0, 0))

    def get_thumb_index_distance(hand):
        return max(0, np.linalg.norm(np.array([int(hand[4].x * width), int(hand[4].y * height)]) - np.array([int(hand[8].x * width), int(hand[8].y * height)]))-20)

    def landmark_to_point(landmark):
        x = landmark.x * width
        y = landmark.y * height
        return np.array([x, y])

    def hand_lines():
        for hand in result.hand_landmarks:
            for i in range(1, 21, 4):
                cv2.line(frame, ((int(hand[i].x * width)), int(hand[i].y * height)), ((int(hand[i+1].x * width)), int(hand[i+1].y * height)), (0, 0, 255), 2)
                cv2.line(frame, ((int(hand[i+1].x * width)), int(hand[i+1].y * height)), ((int(hand[i+2].x * width)), int(hand[i+2].y * height)), (0, 0, 255), 2)
                cv2.line(frame, ((int(hand[i+2].x * width)), int(hand[i+2].y * height)), ((int(hand[i+3].x * width)), int(hand[i+3].y * height)), (0, 0, 255), 2)
            for i in range(5, 14, 4):
                cv2.line(frame, ((int(hand[i].x * width)), (int(hand[i].y * height))), ((int(hand[i+4].x * width)), (int(hand[i+4].y * height))), (0, 0, 255), 2)
            
            cv2.line(frame, ((int(hand[5].x * width)), (int(hand[5].y * height))), ((int(hand[0].x * width)), (int(hand[0].y * height))), (0, 0, 255), 2)
            cv2.line(frame, ((int(hand[17].x * width)), (int(hand[17].y * height))), ((int(hand[0].x * width)), (int(hand[0].y * height))), (0, 0, 255), 2)

            cv2.line(frame, ((int(hand[0].x * width)), (int(hand[0].y * height))), ((int(hand[1].x * width)), (int(hand[1].y * height))), (0, 0, 255), 2)


    def draw_thumb_index(effect_index):
        if len(result.hand_landmarks) == 2:

            pts_list = [(landmark_to_point(result.hand_landmarks[0][4]).astype(int)),
                        (landmark_to_point(result.hand_landmarks[1][4]).astype(int)),
                        (landmark_to_point(result.hand_landmarks[1][8]).astype(int)),
                        (landmark_to_point(result.hand_landmarks[0][8]).astype(int)),]


            pts = np.array(pts_list, dtype=np.int32)
            mask = np.zeros((height, width), dtype=np.uint8)
            cv2.fillPoly(mask, [pts], (255, 255, 255))
            match effect_index:
                case 0: # "green_solid"
                    effect = cv2.fillPoly(frame, [pts], (0, 255, 0))
                case 1: # "red_solid"
                    effect = cv2.fillPoly(frame, [pts], (0, 0, 255))
                case 2: # "blue_solid"
                    effect = cv2.fillPoly(frame, [pts], (255, 0, 0))
                case 3: # "blur"
                    effect = cv2.GaussianBlur(frame, (51, 51), 0)
                case 4: # "gray"
                    effect = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    effect = cv2.cvtColor(effect, cv2.COLOR_GRAY2BGR)
                case 5:
                    effect = background
            frame[mask == 255] = effect[mask == 255]

    def try_make_string():
        global timer
        global previously_pinched
        if len(result.hand_landmarks) == 2:
            currently_pinched = True if get_thumb_index_distance(result.hand_landmarks[0]) == 0 and get_thumb_index_distance(result.hand_landmarks[1]) == 0 else False
            if (datetime.datetime.now() - timer).total_seconds() < 0.5:
                return
            if currently_pinched and not previously_pinched:
                Right = ((landmark_to_point(result.hand_landmarks[0][4]) + landmark_to_point(result.hand_landmarks[0][8])) / 2).astype(int) # Right
                Left = ((landmark_to_point(result.hand_landmarks[1][4]) + landmark_to_point(result.hand_landmarks[1][8])) / 2).astype(int) # Left
                previously_pinched = True
                Strings.append(String(Right, Left))
                timer = datetime.datetime.now()
            previously_pinched = currently_pinched

    def segments_intersect(A, B, C, D):
        string = LineString([A, B])
        finger = LineString([C, D])
        return string.intersects(finger)

    def update_locations():
        for hand_index, hand in enumerate(result.hand_landmarks):
            for i in range(4, 21, 4):
                handedness = result.handedness[hand_index][0].category_name
                previous_locations[handedness][i] = (landmark_to_point(hand[i]))

    def string_hit(string):
        string.hit_time = time.monotonic()
        print(string)

    def string_check():
        for string in Strings:
            for hand_index, hand in enumerate(result.hand_landmarks):
                for i in range(4, 21, 4):
                    if previous_locations[result.handedness[hand_index][0].category_name] and segments_intersect(string.A, string.B, landmark_to_point(hand[i]), previous_locations[result.handedness[hand_index][0].category_name][i]):
                        if (datetime.datetime.now() - string.last_hit).total_seconds() > 0.2:
                            string_hit(string)
                            string.last_hit = datetime.datetime.now()

    def draw_strings():
        for string in Strings:
            if string.hit_time is not None and time.monotonic() - string.hit_time < 0.2:
                cv2.line(frame, string.A, string.B, (0, 252, 255), 3)
            else:
                cv2.line(frame, string.A, string.B, (255, 255, 255), 3)
                string.hit_time = None


    if taking_screenshot:
        time_left = 5 - (time.monotonic() - screenshot_timer)
        if time_left <= 0:
            cv2.imwrite("background.jpg", frame)
            taking_screenshot = False
        else:
            cv2.putText(frame, f"{math.ceil(time_left)}", (width//2-50, height//2+50), cv2.FONT_HERSHEY_SIMPLEX, 10, (255, 255, 0))


    hand_lines()
    draw_fingertips()
    thumb_index_distance()

    draw_thumb_index(effect_index)

    # try_make_string()
    # string_check()
    # draw_strings()
    # update_locations()

    # Keyboard control

    cv2.imshow("webcam", frame)

    key = cv2.waitKey(1) & 0xFF

    match key:
        case 99:
            break
        case 81:
            effect_index = (effect_index-1) % 6
        case 83:
            effect_index = (effect_index+1) % 6
        case 112:
            taking_screenshot = True
            screenshot_timer = time.monotonic()



cap.release()
cv2.destroyAllWindows()
