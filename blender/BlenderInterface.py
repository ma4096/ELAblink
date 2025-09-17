""" Highlevel integration of blender interactions """

import bpy
import numpy as np
import os
#import mathutils

#ob = bpy.data.objects["Armature"]

class BlenderInterface:

    def __init__(self, file, output_dir, armature_name="Armature"):
        bpy.ops.wm.open_mainfile(filepath=file)

        self.file = file
        self.output = output_dir
        self.ob = bpy.data.objects[armature_name]

    def add_animation_and_render(self, time, ELAs, outname, fps=50, offset=None, duration=30, camera=None):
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
        bpy.context.scene.frame_end = int(fps*duration)
        bpy.context.scene.render.filepath = output

        # actual render
        print("Now starting render for " + output + " with " + str(fps) + " fps...")
        bpy.ops.render.render(animation=True)
        print("Finished rendering " + output + "...")

        loc, rot = self.get_frame_positions(bpy.data.objects["Camera"])

        return {"rotation": rot, "location": loc}


    # Lower level

    def close_eye(self, side):
        self.move_eyelids(side, 0.4, -0.3)
        
    def open_eye(self, side):
        self.move_eyelids(side, 0, 0)
        
    def move_eyelids(self, side, top, bot):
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
        for side in ["L","R"]:
            eye = self.ob.pose.bones.get("Eye." + side)
            angles = eye.matrix.to_euler()
            #angles = r.as_euler("zyx", degrees=False)
            
            self.move_eyelids(side, angles.y/2, angles.y/2)        
        return

    def place_gaze_focus(self, vec):
        gf = self.ob.pose.bones.get("gazeFocus")
        gf.head = tuple(vec)
        
    def move_eyelids_ELA(self, ELA, offset=0):
        """ ELA in angles """
        # closed: T:-0.4, B: 0.2
        # open:   T: 0.1  B:-0.2
        if offset == None:
            offset = 0
        top = -np.pi*(ELA+offset)/360 + 0.4
        bot = np.pi*(ELA+offset)/360 - 0.2
        for side in ["L", "R"]:
            self.move_eyelids(side, top, bot)
        
    def add_eye_keyframes(self, frame):
        for side in ["L", "R"]:
            for part in ["Top", "Bottom"]:
                eyelid = self.ob.pose.bones.get("EyeRotator" + part + "." + side)
                eyelid.keyframe_insert(data_path="rotation_euler", frame=frame)
                
    def rm_keyframes(self): # removes all keyframes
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
        """ Load a blink from a time and a ELA (y) array. """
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
        cam = bpy.data.objects["Camera"]
        cam.rotation_mode = "XYZ"
        og_loc = cam.location.copy()
        #print(og_loc)
        #print(camera)
        camera["frames"] = np.array(camera["times"]) * self.fps
        for i in range(len(camera["times"])):
            self.add_camera_frame(cam, i, camera, og_loc)

    def add_camera_frame(self, cam, index, data, base):
        print("Setting keyframes, original values:", cam.location, cam.rotation_euler, base)
        cam.rotation_euler = np.array([data["angle_x"][index], 0, data["angle_z"][index]])#*180/np.pi
        cam.location = np.array(base) + np.array([data["dx"][index], 0, data["dz"][index]])

        cam.keyframe_insert(data_path="rotation_euler", frame=int(data["frames"][index]))
        cam.keyframe_insert(data_path="location", frame=int(data["frames"][index]))
        print("Keyframe set for location", cam.location, "and rotation", cam.rotation_euler, "at frame", int(data["frames"][index]))

    def get_frame_positions(self, obj):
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
        armature = bone.id_data
        # tail = self.self.ob.matrix_world @ bone.matrix @ bone.location
        # actually: world_coordinates = armature.matrix_world @ bone.head <- how to get to bone.head?
        # fix: world_coordinates = armature.matrix_world @ bone.bone.matrix_local @ bone.location
        #bone.location = bone.matrix.inverted_safe() @ (armature.matrix_world.inverted_safe() @ (loc + armature.location))
        #bone.location = bone.bone.matrix_local.inverted_safe() @ (loc - armature.location)/armature.scale[0]
        #bone.location = (armature.matrix_world @ bone.matrix).inverted_safe() @ loc
        bone.location = (armature.matrix_world @ bone.bone.matrix_local).inverted_safe() @ loc
