import matplotlib.pyplot as plt
import cv2
import numpy as np
import json
import os
import glob
import shutil
#from prepare_gsplat import create_camerasfile, create_imagesfile, create_points3Dfile, create_db, undistort_images

# Central, env-overridable path configuration (see paths.py).
from paths import DATA_ROOT

def read_scene_gt(file_path,type,camera_name):   #function reads a camera, object or info file and returns the data
    data_name=None
    assert camera_name=='gray' or camera_name=='realsense' or camera_name=='photoneo' or camera_name=="rgb" or camera_name=='xyz', 'Invalid camera name'
    assert type=='object' or type=='camera' or type=='info', 'Invalid type'
    if type=='object':
        if camera_name=='gray' or camera_name=='rgb':
            data_name='scene_gt.json'
        elif camera_name=='realsense':
            data_name='scene_gt_realsense.json'
        elif camera_name=='photoneo':
            data_name='scene_gt_photoneo.json'
        elif camera_name=='xyz':
            data_name='scene_gt_xyz.json'
    elif type=='camera':
        if camera_name=='gray' or camera_name=='rgb':
            data_name='scene_camera.json'
        elif camera_name=='realsense':
            data_name='scene_camera_realsense.json'
        elif camera_name=='photoneo':
            data_name='scene_camera_photoneo.json'
        elif camera_name=='xyz':
            data_name='scene_camera_xyz.json'

    elif type=='info':
        if camera_name=='gray' or camera_name=='rgb':
            data_name='scene_gt_info.json'
        elif camera_name=='realsense':
            data_name='scene_gt_info_realsense.json'
        elif camera_name=='photoneo':
            data_name='scene_gt_info_photoneo.json'
        elif camera_name=='xyz':
            data_name='scene_gt_info_xyz.json'
    with open(file_path+data_name) as f:
        data=json.load(f)
        return data
def read_halcon_camera_params(filename):
    import struct
    with open(filename, 'rb') as f:
        data = f.read()
    
    if len(data) >= 88:
        focus = struct.unpack('>d', data[-88:-80])[0]
        sx = struct.unpack('>d', data[-40:-32])[0]
        sy = struct.unpack('>d', data[-32:-24])[0]
        cx = struct.unpack('>d', data[-24:-16])[0]
        cy = struct.unpack('>d', data[-16:-8])[0]
        width = struct.unpack('>i', data[-8:-4])[0]
        height = struct.unpack('>i', data[-4:])[0]
        
        fx = focus / sx
        fy = focus / sy
        
        return {
            'w': width,
            'h': height,
            'fl_x': fx,
            'fl_y': fy,
            'cx': cx,
            'cy': cy,
            'camera_model': 'PINHOLE'
        }
    return None
 
    
def get_camera_K(camera_data,im_id):    #function returns the camera matrix K for a given image id from the camera data

    try:
        K=camera_data[im_id]['cam_K']
        K=np.array(K).reshape(3,3)
        return K
    except IndexError as e:
        print(f'Index {im_id} not found in data: {e}')
        return None



def get_image(file_path,im_id,camera_name='gray'):    #function returns an image (gray or depth) with the given image id
    
    assert camera_name=='gray' or camera_name=='depth' or camera_name=='realsense'or camera_name=='xyz' or camera_name=='photoneo' or camera_name=="rgb", 'Invalid image type'
    if camera_name =='realsense':  
        image=cv2.imread(file_path+'rgb_'+camera_name+'/'+f'{int(im_id):06d}'+'.png')
    elif camera_name=='photoneo':
        image=cv2.imread(file_path+'gray_'+camera_name+'/'+f'{int(im_id):06d}'+'.png')
    elif camera_name=='xyz':
        image=cv2.imread(file_path+'gray_'+camera_name+'/'+f'{int(im_id):06d}'+'.png')
    else:   #gray or depth or rgb
        image=cv2.imread(file_path+camera_name+'/'+f'{int(im_id):06d}'+'.png')
        print(f'Read image from {file_path+camera_name+"/"+f"{int(im_id):06d}"+".png"}')
    return image




def get_masks(file_path,im_id,camera_name,folder_out=None, image=None,mask_type='mask_visib'):    #function returns a mask with the given image id
    assert mask_type=='mask_visib' or mask_type=='mask', 'Invalid mask type'
    assert camera_name=='gray' or camera_name=='realsense' or camera_name=='photoneo' or camera_name=='xyz' or camera_name=="rgb", 'Invalid camera name'
    prefix=f'{int(im_id):06d}'
    

    if folder_out is not None:
        os.makedirs(folder_out+mask_type+'_gt/',exist_ok=True) #creating the mask folder
    if image is not None and folder_out is not None:
        os.makedirs(folder_out+'images_distorted/',exist_ok=True)
    masks=[]
    counter=0
    condition=True
    print(f'Starting to read masks of type {mask_type} for camera {camera_name} from {file_path}')
    while condition:
        if camera_name=="rgb" or camera_name=='gray':

            mask=cv2.imread(file_path+mask_type+'/'+f'{prefix}_{counter:06d}'+'.png',cv2.IMREAD_GRAYSCALE) #getting this mask
            masks.append(mask)
            if folder_out is not None:
                shutil.copy(file_path+mask_type+'/'+f'{prefix}_{counter:06d}'+'.png',folder_out+mask_type+'_gt/'+f'{prefix}_{counter:06d}'+'.png')     #instead of reading and writing the masks, they get copied 

            condition=os.path.exists(f'{file_path}{mask_type}/{prefix}_{counter+1:06d}.png')    #checking if the next iteration still exists
            
        else:   
            
            mask=cv2.imread(file_path+mask_type+'_'+camera_name+'/'+f'{prefix}_{counter:06d}'+'.png',cv2.IMREAD_GRAYSCALE) #getting this mask
            print(f'read mask number {counter} from {file_path+mask_type+"_"+camera_name+"/"+f"{prefix}_{counter:06d}"+".png"}')
            masks.append(mask)
            if folder_out is not None:
                shutil.copy(file_path+mask_type+"_"+camera_name+'/'+f'{prefix}_{counter:06d}'+'.png',folder_out+mask_type+'_gt/'+f'{prefix}_{counter:06d}'+'.png')

            condition=os.path.exists(f'{file_path}{mask_type}_{camera_name}/{prefix}_{counter+1:06d}.png')


        if image is not None and folder_out is not None:
            if camera_name =='realsense':  
                shutil.copy(file_path+'rgb_'+camera_name+'/'+prefix+'.png',folder_out+'images_distorted/'+f'{prefix}_{counter:06d}.png') 
            elif camera_name=='photoneo' or camera_name=='xyz':
                shutil.copy(file_path+'gray_'+camera_name+'/'+prefix+'.png',folder_out+'images_distorted/'+f'{prefix}_{counter:06d}.png') 

            else:   #gray or depth or rgb
                print(file_path+camera_name+'/'+prefix+'.png')
                shutil.copy(file_path+camera_name+'/'+prefix+'.png',folder_out+'images_distorted/'+f'{prefix}_{counter:06d}.png') 
    
                            #instead of reading and writing image, they get copied. does not depend on mask type or camera type
        counter+=1
    return masks
    
def show_image(file_path,im_id,points_orig=None,points_x=None,points_y=None,points_z=None,type='gray'):    #function shows an image (gray or depth) with the given image id and plots a list of points
    image=get_image(file_path,im_id,type)
    if points_orig is not None:
        # Draw the points on the image
        for i in range(len(points_orig)):
            cv2.line(
                image,
                (int(points_orig[i][0]), int(points_orig[i][1])),
                (int(points_x[i][0]), int(points_x[i][1])),
                (255, 0, 0), 2
            )
            cv2.line(
                image,
                (int(points_orig[i][0]), int(points_orig[i][1])),
                (int(points_y[i][0]), int(points_y[i][1])),
                (0, 255, 0), 2
            )
            cv2.line(
                image,
                (int(points_orig[i][0]), int(points_orig[i][1])),
                (int(points_z[i][0]), int(points_z[i][1])),
                (0, 0, 255), 2
            )
    # Convert BGR to RGB for display
    img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    plt.imshow(img_rgb, cmap='gray')

    plt.show()
    #save the image (relative to the data root, see paths.py)
    save_path = os.path.join(DATA_ROOT, 'img_poses.png')
    cv2.imwrite(save_path, image)
def get_obj_pose(data,im_id):   #function returns all object poses of the relevant image
    try:
        return data[im_id]
    except IndexError as e:
        print(f'Index {im_id} not found in data: {e}')
        return None
def calculate_pc(K,R,t,length):    #function to calculate the 2D projection of a 3D point in the camera frame P_c
    P_w_orig=np.array([0,0,0,1]) #seems to be the correct world point assumption
    P_w_x=np.array([length,0,0,1]) #x axis point in world coordinates
    P_w_y=np.array([0,length,0,1]) #y axis point in world coordinates
    P_w_z=np.array([0,0,length,1]) #z axis point in world coordinates
    Rt=np.hstack((R,t))
    # project all four points into the image
    P_c_orig=np.dot(K,np.dot(Rt,P_w_orig))
    P_c_x=np.dot(K,np.dot(Rt,P_w_x))
    P_c_y=np.dot(K,np.dot(Rt,P_w_y))
    P_c_z=np.dot(K,np.dot(Rt,P_w_z)) 
    #to inhomogeneous
    P_c_orig=P_c_orig/P_c_orig[2]
    P_c_x=P_c_x/P_c_x[2]
    P_c_y=P_c_y/P_c_y[2]
    P_c_z=P_c_z/P_c_z[2]
    Rt_inv=np.linalg.inv(np.vstack((Rt,[0,0,0,1])))
    
    return P_c_orig,P_c_x,P_c_y,P_c_z,Rt_inv

def calculate_all_pc(camera_data,object_data,im_id,length,mm_to_m=False):    #function to calculate the 2D projection of all 3D points for a given im_id
    K=get_camera_K(camera_data,im_id)
    pose_objcets=get_obj_pose(object_data,im_id)

    points_orig=[]
    points_x=[]
    points_y=[]
    points_z=[]
    c2ms=[]
    for object in pose_objcets:
        R=object['cam_R_m2c']
        t=object['cam_t_m2c']
        R=np.array(R).reshape(3,3)
        t=np.array(t).reshape(3,1)
        if mm_to_m:
            t=t/1000            #assumes that the 

        point_orig,point_x,point_y,point_z,c2m=calculate_pc(K,R,t,length)  
        points_orig.append(point_orig)
        points_x.append(point_x)
        points_y.append(point_y)
        points_z.append(point_z)
        c2ms.append(c2m)
    
    return points_orig,points_x,points_y,points_z,c2ms

def choose_test_cams(c2ms,split=0.9):         #need to think about a good way to choose test cameras, maybe depending on the distance to other train cameras
    #assumes that the c2ms are ordered 
    #first version uses the slpit*length first cameras as train cameras and the rest as test cameras, probably not good but what can you do....
    length=len(c2ms)
    split_idx=int(length*split)
  
    c2ms_train=c2ms[:split_idx]
    print(len(c2ms_train))
    c2ms_test=c2ms[split_idx:]
    print(len(c2ms_test))
    
    c2ms_train_indices = list(range(split_idx)) #these two lines only work when c2ms is split at one point instead of picking random test cameras
    c2ms_test_indices = list(range(split_idx, length))



    
    return c2ms_train,c2ms_test,c2ms_train_indices,c2ms_test_indices



def write_c2m_json(c2ms,K,im_id,image,folder_out,da3_depth): # function for writing c2m matrices in a json file, not completely in the Nerfstudio format yet
    change_z = [[1.0, 0.0, 0.0, 0.0],              #opencv/blender conversion
                [0.0, -1, 0.0, 0.0],
                [0.0, 0.0, -1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0]]  
    frames = []
    for idx, matrix in enumerate(c2ms):
        matrix = np.dot(matrix, change_z)
        frame = {
        "file_path": f"images/{int(im_id):06d}_000000.png",
        "mask_visib_path": f"mask_visib/{int(im_id):06d}_{idx:06d}.png",
        "mask_path": f"mask/{int(im_id):06d}_{idx:06d}.png",
        "mask_visib_gt_path": f"mask_visib_gt/{int(im_id):06d}_{idx:06d}.png",
        "mask_gt_path": f"mask_gt/{int(im_id):06d}_{idx:06d}.png",
        "transform_matrix": matrix.tolist(),
        'colmap_im_id':f"{idx:06d}"
    }        
        if da3_depth:
            frame['depth_path']=f"depth/{int(im_id):06d}_000000_depth.png"
        frames.append(frame)

    print("Writing to JSON...")
    # Write to JSON
    height, width = image.shape[:2]
    output = {
        "w": width,
        "h": height,
        "fl_x": K[0, 0],
        "fl_y": K[1, 1],
        "cx": K[0, 2],
        "cy": K[1, 2],
        "camera_model": "PINHOLE",
        "frames": frames
    }

    # Save to file
    if not os.path.exists(folder_out):
        os.makedirs(folder_out)
    with open(folder_out+"transforms.json", "w") as f:
        json.dump(output, f, indent=4)
    print("transforms.json successfully written!")

def write_c2m_json_test_train(c2ms_train,c2ms_test,c2ms_train_indices,c2ms_test_indices,K,im_id,image,folder_out,da3_depth): #     #if c2ms_test is none, only a transforms.json is written, else a transforms_train.json as well as a transforms_test.json are written
    change_z = [[1.0, 0.0, 0.0, 0.0],              #opencv/blender conversion
                [0.0, -1, 0.0, 0.0],
                [0.0, 0.0, -1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0]]  
    frames_train = []
    frames_test = []
    for matrix,idx in zip(c2ms_train,c2ms_train_indices):
        matrix = np.dot(matrix, change_z)
        frame = {
        "file_path": f"images/{int(im_id):06d}_000000.png",
        "mask_visib_path": f"mask_visib/{int(im_id):06d}_{idx:06d}.png",
        "mask_path": f"mask/{int(im_id):06d}_{idx:06d}.png",
        "mask_visib_gt_path": f"mask_visib_gt/{int(im_id):06d}_{idx:06d}.png",
        "mask_gt_path": f"mask_gt/{int(im_id):06d}_{idx:06d}.png",
        "transform_matrix": matrix.tolist(),
        'colmap_im_id':f"{idx:06d}"
}
        if da3_depth:
            frame['depth_path']=f"depth/{int(im_id):06d}_000000_depth.png"
        frames_train.append(frame)
    for matrix,idx in zip(c2ms_test,c2ms_test_indices):
        matrix = np.dot(matrix, change_z)
        frame = {
        "file_path": f"images/{int(im_id):06d}_000000.png",
        "mask_visib_path": f"mask_visib/{int(im_id):06d}_{idx:06d}.png",
        "mask_path": f"mask/{int(im_id):06d}_{idx:06d}.png",
        "mask_visib_gt_path": f"mask_visib_gt/{int(im_id):06d}_{idx:06d}.png",
        "mask_gt_path": f"mask_gt/{int(im_id):06d}_{idx:06d}.png",
        "transform_matrix": matrix.tolist(),
        'colmap_im_id':f"{idx:06d}"}
        if da3_depth:
            frame['depth_path']=f"depth/{int(im_id):06d}_000000_depth.png"
        frames_test.append(frame)
    print("Writing to JSON...")
    # Write to JSON
    height, width = image.shape[:2]
    output_train = {
        "w": width,
        "h": height,
        "fl_x": K[0, 0],
        "fl_y": K[1, 1],
        "cx": K[0, 2],
        "cy": K[1, 2],
        "camera_model": "PINHOLE",
        "frames": frames_train
    }
    output_test = {
        "w": width,
        "h": height,
        "fl_x": K[0, 0],
        "fl_y": K[1, 1],
        "cx": K[0, 2],
        "cy": K[1, 2],
        "camera_model": "PINHOLE",
        "frames": frames_test
    }
    # Save to file
    if not os.path.exists(folder_out):
        os.makedirs(folder_out)
    with open(folder_out+"transforms_train.json", "w") as f:
        json.dump(output_train, f, indent=4)
    print("transforms_train.json successfully written!")
    with open(folder_out+"transforms_test.json", "w") as f:
        json.dump(output_test, f, indent=4)
    print("transforms_test.json successfully written!")
    
def apply_mask(image, masks, im_id, path=None, show=True,points_orig=None,points_x=None,points_y=None,points_z=None): # function to apply a mask on an image
    maskeds = []
    for idx, mask in enumerate(masks):
        #mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
        masked = cv2.bitwise_and(image, image, mask=mask)
        maskeds.append(masked)
        if path is not None:
            cv2.imwrite(os.path.join(path, f'{int(im_id):06d}_{idx:06d}.png'), masked)

        if points_orig is not None:
        # Draw the points on the image
        
            cv2.line(
                masked,
                (int(points_orig[idx][0]), int(points_orig[idx][1])),
                (int(points_x[idx][0]), int(points_x[idx][1])),
                (255, 0, 0), 2
            )
            cv2.line(
                masked,
                (int(points_orig[idx][0]), int(points_orig[idx][1])),
                (int(points_y[idx][0]), int(points_y[idx][1])),
                (0, 255, 0), 2
            )
            cv2.line(
                masked,
                (int(points_orig[idx][0]), int(points_orig[idx][1])),
                (int(points_z[idx][0]), int(points_z[idx][1])),
                (0, 0, 255), 2
            )
            if show is True:
                plt.imshow(masked)
                plt.show()
    return maskeds

def create_colmap_folders(directory_out): # function that uses colmap to undistort the images. Colmap datastructure needed
    camera_params=create_camerasfile(directory=directory_out)
    create_imagesfile(directory=directory_out)
    create_points3Dfile(directory=directory_out)
    create_db(directory_out, camera_params)

    

def preprocess(datasets):   # doing the whole pprocessing of the xyz data for one image.
    for dataset in datasets:
        folder=dataset['folder']
        camera_name=dataset['camera_name']
        folder_out=dataset['folder_out']
        image_name=dataset['image_name']
        mm_to_m=dataset['mm_to_m']
        undistort=dataset['undistort']
        da3_depth=dataset['da3_depth']
        has_gt = dataset.get('gt', True)
        print(folder,camera_name,folder_out,image_name, f"gt={has_gt}")
        os.makedirs(folder_out,exist_ok=True)   #create the output folder if it does not exist
        
        if has_gt:
            camera_data = read_scene_gt(folder, 'camera', camera_name)
        else:
            camera_data = None
        print(image_name)
        print(camera_name)
        image = get_image(folder, image_name, camera_name)
        
        os.makedirs(folder_out+'images/',exist_ok=True)
        cv2.imwrite(folder_out+'images/'+f'{int(image_name):06d}_000000.png',image)

        if has_gt:
            data = read_scene_gt(folder, 'object', camera_name)
            points_orig,points_x,points_y,points_z,c2ms=calculate_all_pc(camera_data,data,image_name,0.03,mm_to_m)
            show_image(folder,image_name,points_orig,points_x,points_y,points_z,camera_name)

            masks_visib = get_masks(folder, image_name, camera_name, folder_out, image, 'mask_visib')
            os.makedirs(folder_out+'mask_visib_gt/',exist_ok=True)
            for idx, mask_visib in enumerate(masks_visib):
                cv2.imwrite(folder_out+'mask_visib_gt/'+f'{int(image_name):06d}_{idx:06d}.png',mask_visib)

            masks=get_masks(folder,image_name,camera_name,folder_out,image,'mask')
            os.makedirs(folder_out+'mask_gt/',exist_ok=True)
            for idx, mask in enumerate(masks):
                cv2.imwrite(folder_out+'mask_gt/'+f'{int(image_name):06d}_{idx:06d}.png',mask)

            c2ms_train,c2ms_test,c2ms_train_index,c2ms_test_index=choose_test_cams(c2ms,split=0.9)
            
            write_c2m_json_test_train(c2ms_train,c2ms_test,c2ms_train_index,c2ms_test_index,get_camera_K(camera_data,image_name),image_name,image,folder_out,da3_depth)
            write_c2m_json(c2ms,get_camera_K(camera_data,image_name),image_name,image,folder_out,da3_depth)
        else:
            # When no GT exists, we read from camera_params.dat to get intrinsics
            # and write transforms.json without ground truth poses
            params_file = os.path.join(folder, "camera_params.dat")
            params = read_halcon_camera_params(params_file) if os.path.exists(params_file) else None
            
            if params is not None:
                output = {
                    "w": params['w'],
                    "h": params['h'],
                    "fl_x": params['fl_x'],
                    "fl_y": params['fl_y'],
                    "cx": params['cx'],
                    "cy": params['cy'],
                    "camera_model": "PINHOLE",
                    "frames": []
                }
                with open(os.path.join(folder_out, "transforms.json"), "w") as f:
                    json.dump(output, f, indent=4)
            else:
                input(f"Warning: neither GT nor {params_file} found. generating dummy transforms. Uncalibrated camera or wrong calibration path? Press Enter to continue...")
                #simply create empty transforms here and fill it with colmap estimates later on.
                output = {}
                with open(os.path.join(folder_out, "transforms.json"), "w") as f:
                    json.dump(output, f, indent=4)
        # if undistort:  #if undistort is true, the images are undistorted using colmap
        #    create_colmap_folders(folder_out)
        #    undistort_images(folder_out)  #undistort the images, this is only needed for the xyz data, not for the other cameras
        #maskeds=apply_mask(image,masks,image_name,folder_out,show=True,points_orig=points_orig,points_x=points_x,points_y=points_y,points_z=points_z)  #apply the masks to the images and save them in the output folder
        
def vis(processing):
    for dataset in processing:
        folder = dataset['folder']
        camera_name = dataset['camera_name']
        image_name = dataset['image_name']
        folder_out = dataset['folder_out']
        
        has_gt = dataset.get('gt', True)
        
        # Get image and masks
        image = get_image(folder, image_name, camera_name)
        
        if not has_gt:
            print(f"Skipping visualization for {image_name} because gt=False")
            continue

        masks_visib = get_masks(folder, image_name, camera_name, mask_type='mask_visib')
        
        # Read data
        data = read_scene_gt(folder, 'object', camera_name)
        camera_data = read_scene_gt(folder, 'camera', camera_name)
        
        # Calculate poses
        points_orig, points_x, points_y, points_z, c2ms = calculate_all_pc(
            camera_data, data, image_name, 0.03, dataset['mm_to_m']
        )
        
        # Create a copy for visualization
        vis_image = image.copy().astype(np.float32)
        
        # Overlay masks with random colors and alpha blending
        for idx, mask in enumerate(masks_visib):
            # Generate random color (BGR format)
            random_color = np.random.randint(0, 256, 3)
            alpha = 0.4  # Transparency level (0-1)
            
            # Create colored overlay
            colored_mask = np.zeros_like(image, dtype=np.float32)
            for c in range(3):
                colored_mask[:, :, c] = mask / 255.0 * random_color[c]
            
            # Alpha blend
            mask_bool = (mask > 0).astype(np.float32)[:, :, np.newaxis]
            vis_image = vis_image * (1 - alpha * mask_bool) + colored_mask * alpha * mask_bool
        
        # Convert back to uint8
        vis_image = vis_image.astype(np.uint8)
        
        # Draw pose axes
        for idx in range(len(points_orig)):
            cv2.line(
                vis_image,
                (int(points_orig[idx][0]), int(points_orig[idx][1])),
                (int(points_x[idx][0]), int(points_x[idx][1])),
                (255, 0, 0), 2
            )
            cv2.line(
                vis_image,
                (int(points_orig[idx][0]), int(points_orig[idx][1])),
                (int(points_y[idx][0]), int(points_y[idx][1])),
                (0, 255, 0), 2
            )
            cv2.line(
                vis_image,
                (int(points_orig[idx][0]), int(points_orig[idx][1])),
                (int(points_z[idx][0]), int(points_z[idx][1])),
                (0, 0, 255), 2
            )
        
        # Create visualization folder and save image
        vis_folder = os.path.join(folder_out, 'visualization')
        os.makedirs(vis_folder, exist_ok=True)
        
        # Save as BGR (OpenCV format)
        output_path = os.path.join(vis_folder, f'{int(image_name):06d}_poses_masks.png')
        cv2.imwrite(output_path, vis_image)
        
        print(f"Visualization saved to: {output_path}")


if __name__ == "__main__":
    import argparse
    import json as _json
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True,
                        help="JSON-encoded processing config list")
    args, _ = parser.parse_known_args()
    processing = _json.loads(args.config)
    preprocess(processing)