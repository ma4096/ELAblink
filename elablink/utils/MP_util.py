from mediapipe import solutions
from mediapipe.framework.formats import landmark_pb2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import matplotlib.pyplot as plt
import cv2

from scipy.spatial.transform import Rotation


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
  return len(detection_result.face_landmarks) != 0

def get_xyz(frame_detection_result, landmarks, imshape, face_width=None, debug=False):
  """ Get x,y,z values of specified landmarks from a frame_detection_results
  Only uses the first face in the frame_detection_result.

  Transformation to metric space is done according to "https://storage.googleapis.com/mediapipe-assets/Model%20Card%20MediaPipe%20Face%20Mesh%20V2.pdf".

  :param tuple imshape: width and height of the original image

  :returns: len(landmarks)x3 np.array
  """
  # calculate the face width if it was not passed
  # do that outside and pass width for better time performance
  if face_width == None: 
    face_width = get_face_width(frame_detection_result, imshape, debug=debug)

  if landmarks == -1:
    landmarks = np.arange(0, 478)
    face_width = 1

  lms = np.array(frame_detection_result.face_landmarks[0])[landmarks]
  #print(vert_angle)

  if debug:
    print("ENTERED get_xyz:")
    print("TRANS MAT:", frame_detection_result.facial_transformation_matrixes[0])
    print("IMAGE SIZE", imshape)
  #print(lms, frame_detection_result.face_landmarks[0])
  output = []
  for i,lm in enumerate(lms):
      # remove influence of video aspect ratio
      x = lm.x# * imshape[1]/imshape[0]
      y = lm.y * imshape[0]/imshape[1]
      #z = (lm.z * 10 * face_width) if face_width != -1 else 0
      #z = (lm.z * 0.34 / face_width) if face_width != -1 else 0 # less heuristic, but not working for different distances from the camera
      z = lm.z * 1.7 / face_width if face_width != -1 else 0 # 
      #z = lm.z * 2 if face_width != -1 else 0 # most heuristic, okay results, good replication

      #print(x)
      if debug:
        print("COORDS (LM):", lm.x, lm.y, lm.z ,x,y,z)

      row = [x,y,z]
      output.append(row)

  return np.array(output)

def get_face_width(frame_detection_result, imshape, debug=False):
  """ Calculates the width of the face in px by getting the x,y coordinates of the horizontally outermost points and the nose on the face and performing (2D) pythagoras on them pairwise, selecting the biggest distance as the face width. """

  #print(dir(frame_detection_result.face_landmarks[0][0]))

  distance = -frame_detection_result.facial_transformation_matrixes[0][2,3]
  # vector rotation_matrix*(0,0,1)
  z_vector_transformed = frame_detection_result.facial_transformation_matrixes[0][:3,2]
  # dot product < rotation_matrix * (0,0,1), (0,0,1) >
  z_vector_projected = frame_detection_result.facial_transformation_matrixes[0][2,2]

  #print("Z VEC", z_vector_projected)

  height_coords = get_xyz(frame_detection_result, MP_Face_Landmarks.HEIGHT_POINTS, imshape, face_width=-1, debug=False)
  #angles[2]

  coords = get_xyz(frame_detection_result, MP_Face_Landmarks.WIDTH_POINTS, imshape, face_width=-1, debug=False)

  # my favorite semi one liner so far :)
  # goes from [[a,b,0],[c,d,0], [e,f,0], ...] to max(sqrt((a-c)^2 + (b-d)^2), ...)
  widths = []
  for r in np.array([
      [1,0,0,0,-1],
      [1,0,0,-1,0],
      [1,0,-1,0,0],
      [0,-1,0,0,1],
      [0,0,-1,0,1]
    ]):
    width = np.sqrt(np.sum(np.power(np.sum(coords*r.reshape((5,1)), axis=0), 2)))
    widths.append(width)
  
  width = max(widths)

  heights = []
  for r in np.array([[0,1,-1],[-1,0,1],[1,-1,0]]):
    height = np.sqrt(np.sum(np.power(np.sum(height_coords*r.reshape((3,1)), axis=0), 2)))
    heights.append(height)

  height = max(heights)

  if debug: print("FACE W, D:", width, distance)
  return z_vector_projected
  #return width * z_vector_projected
  #return width * ((distance/40))# + (40/distance))/2 # this is very good for movement towards camera
  #return width * (distance/100)
  #return width / (distance/38)
  #return (width)/(height*(imshape[1]/imshape[0]))


class MP_Face_Landmarks:
    """ Class for storing the indices of different parts of the face. The eye is named after the perspective of the face, not the camera.

    Order is from the center outward.
    """
    LEFT_EYE = [362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382, 473, 476, 475, 474, 477]
    LEFT_UPPER_EYE_LID = LEFT_EYE[1:8]
    LEFT_LOWER_EYE_LID = LEFT_EYE[15:8:-1]
    LEFT_UPPER_EYE_LID_WITH_CORNERS = LEFT_EYE[0:9]
    LEFT_LOWER_EYE_LID_WITH_CORNERS = [362] + LEFT_EYE[15:7:-1]
    LEFT_EYE_CORNERS = [362, 263]
    LEFT_EYE_IRIS = [476, 475, 474, 477]

    RIGHT_EYE = [133, 173, 157, 158, 159, 160, 161, 246, 33, 7, 163, 144, 145, 153, 154, 155, 468, 469, 470, 471, 472]
    RIGHT_UPPER_EYE_LID = RIGHT_EYE[1:8]
    RIGHT_LOWER_EYE_LID = RIGHT_EYE[15:8:-1]
    RIGHT_UPPER_EYE_LID_WITH_CORNERS = RIGHT_EYE[0:9]
    RIGHT_LOWER_EYE_LID_WITH_CORNERS = [133] + RIGHT_EYE[15:7:-1]
    RIGHT_EYE_CORNERS = [133, 33]
    RIGHT_EYE_IRIS = [469, 470, 471, 472]

    FOREHEAD = [67, 109, 10, 338, 297, 299, 337, 151, 108, 69]

    # the two outermost points on the face and the nose (in the middle)
    # used for calculating the absolute width of the face in px coords and subsequently transforming z-coordinates of landmarks into px.
    WIDTH_POINTS = [127, 50, 4, 280, 356]
    HEIGHT_POINTS = [10, 4, 152]
