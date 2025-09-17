from mediapipe import solutions
from mediapipe.framework.formats import landmark_pb2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import matplotlib.pyplot as plt
import cv2


def draw_landmarks_on_image(rgb_image, detection_result):
  face_landmarks_list = detection_result.face_landmarks
  annotated_image = np.copy(rgb_image)

  # Loop through the detected faces to visualize.
  for idx in range(len(face_landmarks_list)):
    face_landmarks = face_landmarks_list[idx]

    # Draw the face landmarks.
    face_landmarks_proto = landmark_pb2.NormalizedLandmarkList()
    face_landmarks_proto.landmark.extend([
      landmark_pb2.NormalizedLandmark(x=landmark.x, y=landmark.y, z=landmark.z) for landmark in face_landmarks
    ])

    solutions.drawing_utils.draw_landmarks(
        image=annotated_image,
        landmark_list=face_landmarks_proto,
        connections=mp.solutions.face_mesh.FACEMESH_TESSELATION,
        landmark_drawing_spec=None,
        connection_drawing_spec=mp.solutions.drawing_styles
        .get_default_face_mesh_tesselation_style())
    solutions.drawing_utils.draw_landmarks(
        image=annotated_image,
        landmark_list=face_landmarks_proto,
        connections=mp.solutions.face_mesh.FACEMESH_CONTOURS,
        landmark_drawing_spec=None,
        connection_drawing_spec=mp.solutions.drawing_styles
        .get_default_face_mesh_contours_style())
    solutions.drawing_utils.draw_landmarks(
        image=annotated_image,
        landmark_list=face_landmarks_proto,
        connections=mp.solutions.face_mesh.FACEMESH_IRISES,
          landmark_drawing_spec=None,
          connection_drawing_spec=mp.solutions.drawing_styles
          .get_default_face_mesh_iris_connections_style())

  return annotated_image

def plot_face_blendshapes_bar_graph(face_blendshapes):
    # Extract the face blendshapes category names and scores.
    face_blendshapes_names = [face_blendshapes_category.category_name for face_blendshapes_category in face_blendshapes]
    face_blendshapes_scores = [face_blendshapes_category.score for face_blendshapes_category in face_blendshapes]
    # The blendshapes are ordered in decreasing score value.
    face_blendshapes_ranks = range(len(face_blendshapes_names))

    fig, ax = plt.subplots(figsize=(12, 12))
    bar = ax.barh(face_blendshapes_ranks, face_blendshapes_scores, label=[str(x) for x in face_blendshapes_ranks])
    ax.set_yticks(face_blendshapes_ranks, face_blendshapes_names)
    ax.invert_yaxis()

    # Label each bar with values
    for score, patch in zip(face_blendshapes_scores, bar.patches):
        plt.text(patch.get_x() + patch.get_width(), patch.get_y(), f"{score:.4f}", va="top")

    ax.set_xlabel('Score')
    ax.set_title("Face Blendshapes")
    plt.tight_layout()
    plt.show()

def detection_success(detection_result):
  return len(detection_result.face_blendshapes) != 0

def get_xyz(frame_detection_result, landmarks):
  """ Get x,y,z values of specified landmarks from a frame_detection_results
  Only uses the first face in the frame_detection_result.

  :returns: len(landmarks)x3 np.array
  """
  lms = np.array(frame_detection_result.face_landmarks[0])[landmarks]
  #print(lms, frame_detection_result.face_landmarks[0])
  output = []
  for lm in lms:
      row = [lm.x, lm.y, lm.z]
      output.append(row)

  return np.array(output)


class MP_Face_Landmarks:
    """ Class for storing the indices of different parts of the face. The eye is named after the perspective of the face, not the camera.

    Order is from the center outward.
    """
    LEFT_EYE = [362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382, 473, 476, 475, 474, 477]
    LEFT_UPPER_EYE_LID = LEFT_EYE[1:8]
    LEFT_LOWER_EYE_LID = LEFT_EYE[15:8:-1]
    LEFT_EYE_CORNERS = [362, 263]
    LEFT_EYE_IRIS = [476, 475, 474, 477]

    RIGHT_EYE = [133, 173, 157, 158, 159, 160, 161, 246, 33, 7, 163, 144, 145, 153, 154, 155, 468, 469, 470, 471, 472]
    RIGHT_UPPER_EYE_LID = RIGHT_EYE[1:8]
    RIGHT_LOWER_EYE_LID = RIGHT_EYE[15:8:-1]
    RIGHT_EYE_CORNERS = [133, 33]
    RIGHT_EYE_IRIS = [469, 470, 471, 472]

    FOREHEAD = [67, 109, 10, 338, 297, 299, 337, 151, 108, 69]