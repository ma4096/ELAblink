""" Highlevel integration of blender interactions """

import bpy
import numpy as np
import os
#import mathutils

#ob = bpy.data.objects["Armature"]

class BlenderInterface:
    """A interface class to work with the blender API supporting most basic interaction needed for generating synthetic data at the scope of the paper/project
    """

    def __init__(self, file, output_dir, armature_name="Armature"):
        """Loads the given blender scene into Blender and sets up the render output.

        Args:
            file (str, path-like): Path to a blender scene file (.blend), e.g. "scenes/rigtest.blend"
            output_dir (str, path-like): Path to a directory where all the outputs should be rendered to
            armature_name (str, optional): Name of the armature in the scene that should be selected to be manipulated. E.g. "Armature" in "scene/rigtest.blend". Defaults to "Armature".
        """
        bpy.ops.wm.open_mainfile(filepath=file)

        self.file = file
        self.output = output_dir
        self.ob = bpy.data.objects[armature_name]

    def add_animation_and_render(self, time, ELAs, outname, fps=50, offset=None, duration=30, camera=None):
        """Remove all old keyframes and set new one according to the passed data. Render it to the passed name at the given FPS, offset and duration.

        Args:
            time (lsit): The times of ELA values
            ELAs (list): ELA values at each time of the time list
            outname (str, path-like): Name of the output file in the directory defined in BlenderInterface.__init__
            fps (int, optional): Frame per seconds of the rendered video. Defaults to 50.
            offset (float, optional): Center of a blink as an offset in degrees to the zero baseline (horizontal). Defaults to None.
            duration (int, optional): Duration of the video in seconds. Defaults to 30.
            camera (dict, optional): Description of the camera movement as returned as "camera" in the rdict of BlinkGenerator.get_blink_sequence. Defaults to None.

        Returns:
            dict: Dict containing rotation and location data of the camera
        """
        self.fps = fps
        self.rm_keyframes()
        self.load_from_arrays(time, ELAs, fps=fps, offset=offset)
        if camera != None:
            self.move_and_rotate_camera(camera)

        # getting the output name
        output = os.path.join(self.output, outname)

        # configuring output
        bpy.context.scene.render.image_settings.file_format = "FFMPEG"
        bpy.context.scene.render.ffmpeg.format = "MPEG4" # this changes the output file format form mkv to mp4 (optimises filenames because they are passed as XXX.mp4)
        bpy.context.scene.render.fps = fps
        bpy.context.scene.frame_end = int(fps*duration + 1)
        bpy.context.scene.render.filepath = output

        # actual render
        print("Now starting render for " + output + " with " + str(fps) + " fps...")
        bpy.ops.render.render(animation=True)
        print("Finished rendering " + output + "...")

        loc, rot = self.get_frame_positions(bpy.data.objects["Camera"])

        return {"rotation": rot, "location": loc}


    # Lower level

    def close_eye(self, side):
        """Closes the eye on one side of the standard model

        Args:
            side (str): "L" or "R" for left or right side.
        """
        self.move_eyelids(side, 0.4, -0.3)
        
    def open_eye(self, side):
        """Opens the eye on one side of the standard model

        Args:
            side (str): "L" or "R" for left or right side.
        """
        self.move_eyelids(side, 0, 0)
        
    def move_eyelids(self, side, top, bot):
        """Rotate the eyelids to a certain angle (radians)

        Args:
            side (str): Which eye ("L" or "R")
            top (float): Angle of the upper eyelid
            bot (float): Angle of the lower eyelid
        """
        eyelidTop = self.ob.pose.bones.get("EyeRotatorTop." + side)
        eyelidBottom = self.ob.pose.bones.get("EyeRotatorBottom." + side)
        
        eyelidTop.rotation_mode = "XYZ"
        eyelidBottom.rotation_mode = "XYZ"
        
        if side == "L": # correct vector orientations
            bot = -bot
            top = -top
        
        eyelidBottom.rotation_euler = tuple([0,bot,0])
        eyelidTop.rotation_euler = tuple([0,top,0])
        
    def adapt_eyelids_to_gaze(self):
        """Approximates the eyelid rotation to match the orientation of the eye
        """
        for side in ["L","R"]:
            eye = self.ob.pose.bones.get("Eye." + side)
            angles = eye.matrix.to_euler()
            #angles = r.as_euler("zyx", degrees=False)
            
            self.move_eyelids(side, angles.y/2, angles.y/2)        
        return

    def place_gaze_focus(self, vec):
        """Places the bone that the eyes follow at a certain location, so the eyes look at that point.

        Args:
            vec (list, array-like): XYZ of the new position
        """
        gf = self.ob.pose.bones.get("gazeFocus")
        gf.head = tuple(vec)
        
    def move_eyelids_ELA(self, ELA, offset=0):
        """Move the eyelids of both eyes according to a passed ELA and offset

        Args:
            ELA (float): angle between both eyelids in degrees
            offset (int, optional): Offset in degrees from both eyelids to the neutral horizontal when they are closed. Defaults to 0.
        """
        # closed: T:-0.4, B: 0.3
        # open:   T: 0.1  B:-0.2
        if offset == None:
            offset = 0
        top = -np.pi*(ELA+offset)/360 + 0.4
        bot = np.pi*(ELA+offset)/360 - 0.3
        for side in ["L", "R"]:
            self.move_eyelids(side, top, bot)
        
    def add_eye_keyframes(self, frame):
        """Add keyframes to the eyelids at the passed frame.

        Args:
            frame (int): frame where the keyframe should be inserted.
        """
        for side in ["L", "R"]:
            for part in ["Top", "Bottom"]:
                eyelid = self.ob.pose.bones.get("EyeRotator" + part + "." + side)
                eyelid.keyframe_insert(data_path="rotation_euler", frame=frame)
                
    def rm_keyframes(self): # removes all keyframes
        """Remove all keyframes.
        """
        bpy.ops.object.mode_set(mode='OBJECT')  
        bpy.ops.object.select_all(action='SELECT')
        selected = bpy.context.selected_objects
        for x in selected:
            x.animation_data_clear()
            #selected[x].select_set(True)
            #bpy.ops.anim.keyframe_clear_v3d()
        #bpy.ops.anim.keyframe_clear_v3d()
        #for side in ["L", "R"]:
        #    for part in ["Top", "Bottom"]:
        #        eyelid = self.ob.pose.bones.get(f"EyeRotator{part}.{side}")
        #        #eyelid.animation_data.action = None
        #        eyelid.keyframe_points = None
                
    def load_from_arrays(self, x, y, fps=50, offset=None):
        """ Load a blink from a time and a ELA (y) array by adding them to the animation """
        if type(offset) == type(None) or offset[0] == None:
            offset = 0*x
        for t, ELA, off in zip(x, y, offset):
            frame = int(t*fps)
            #print(off)
            #raise ValueError(f"Frame: {x}")
            self.move_eyelids_ELA(ELA, offset=off)
            self.add_eye_keyframes(frame)
            #print("Added keyframe for eyes at " + str(frame) + " at " + str(t) + "s")

    def move_and_rotate_camera(self, camera):
        """Place keyframes and set location/rotation of the camera at passed times

        Args:
            camera (dict): location, times and rotation of the camera as returned as "camera" in the rdict of BlinkGenerator.get_blink_sequence
        """
        cam = bpy.data.objects["Camera"]
        cam.rotation_mode = "XYZ"
        og_loc = cam.location.copy()
        #print(og_loc)
        #print(camera)
        camera["frames"] = np.array(camera["times"]) * self.fps
        for i in range(len(camera["times"])):
            self.add_camera_frame(cam, i, camera, og_loc)

    def add_camera_frame(self, cam, index, data, base):
        """Add a keyframe with orientation and location to a camera

        Args:
            cam (bpy Object): selected camera blender object
            index (int): index in the data contained lists
            data (dict): camera dict as returned as "camera" in the rdict of BlinkGenerator.get_blink_sequence
            base (list, array-like): base location of the camera.
        """
        print("Setting keyframes, original values:", cam.location, cam.rotation_euler, base)
        cam.rotation_euler = np.array([data["angle_x"][index], 0, data["angle_z"][index]])#*180/np.pi
        cam.location = np.array(base) + np.array([data["dx"][index], 0, data["dz"][index]])

        cam.keyframe_insert(data_path="rotation_euler", frame=int(data["frames"][index]))
        cam.keyframe_insert(data_path="location", frame=int(data["frames"][index]))
        print("Keyframe set for location", cam.location, "and rotation", cam.rotation_euler, "at frame", int(data["frames"][index]))

    def get_frame_positions(self, obj):
        """Get the position/orientation of the object at all frames

        Args:
            obj (bpy Object): the object to be analyzed

        Returns:
            dict, dict: location, rotation
        """
        location, rotation = {"x": [], "y": [], "z": []}, {"x": [], "y": [], "z": []}

        for i in range(bpy.context.scene.frame_end):
            bpy.context.scene.frame_set(i)
            loc = obj.location
            rot = obj.rotation_euler
            location["x"].append(loc.x)
            location["y"].append(loc.y)
            location["z"].append(loc.z)
            rotation["x"].append(rot.x)
            rotation["y"].append(rot.y)
            rotation["z"].append(rot.z)

        bpy.context.scene.frame_set(0)
        return location, rotation

    def set_global_pos(self, bone, loc):
        """Sets the global position of a bone in the armature.

        This is not fully tested and was not really used in the paper.

        Args:
            bone (bpy Armature Bone): bone to be moved
            loc (np.array): new location (XYZ)
        """
        armature = bone.id_data
        # tail = self.self.ob.matrix_world @ bone.matrix @ bone.location
        # actually: world_coordinates = armature.matrix_world @ bone.head <- how to get to bone.head?
        # fix: world_coordinates = armature.matrix_world @ bone.bone.matrix_local @ bone.location
        #bone.location = bone.matrix.inverted_safe() @ (armature.matrix_world.inverted_safe() @ (loc + armature.location))
        #bone.location = bone.bone.matrix_local.inverted_safe() @ (loc - armature.location)/armature.scale[0]
        #bone.location = (armature.matrix_world @ bone.matrix).inverted_safe() @ loc
        bone.location = (armature.matrix_world @ bone.bone.matrix_local).inverted_safe() @ loc
