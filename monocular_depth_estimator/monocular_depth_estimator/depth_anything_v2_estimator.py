#!/usr/bin/python3

import os
import rospy
import cv2
import torch

import numpy as np

import time

import rospkg
from std_msgs.msg import Header
from sensor_msgs.msg import Image, PointCloud2, CameraInfo
from cv_bridge import CvBridge, CvBridgeError


from DepthAnythingV2dir.metric_depth.depth_anything_v2.dpt import DepthAnythingV2

import time

class DepthAnythingV2MonocularEstimator:
    def __init__(self):
        
        #----------------------------------------------------------------------------------
        ## Topics

        self.rgb_topic = rospy.get_param('~rgb_topic', '/camera/color/image_raw')
        self.camerainfo_topic = rospy.get_param('~camerainfo_topic', '/camera/color/camera_info')
        self.depth_topic = rospy.get_param('~depth_topic', '/camera/color/estimated_depth')
                
        self.frame_id = rospy.get_param("~frame_id", "camera_color_optical_frame")
        
        #----------------------------------------------------------------------------------
        ## DA-V2 Model

        self.model_configs = {
            'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
            'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
            'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]}
            }

        self.encoder = 'vits' # or 'vits', 'vitb', 'vitl'
        self.dataset = 'hypersim' # 'hypersim' for indoor model, 'vkitti' for outdoor model
        self.max_depth = 20 # 20 for indoor model, 80 for outdoor model

        DEVICE = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'

        rp = rospkg.RosPack()
        package_path = rp.get_path('monocular_depth_estimator')
        checkpoint_path = os.path.join(package_path,"src/DepthAnythingV2dir/checkpoints",f"depth_anything_v2_metric_{self.dataset}_{self.encoder}.pth")
        
        model = DepthAnythingV2(**{**self.model_configs[self.encoder], 'max_depth': self.max_depth})
        model.load_state_dict(torch.load(checkpoint_path, map_location='cpu'))
        self.model = model.to(DEVICE).eval()

        self.cv_bridge = CvBridge() ## cv-bridge

        #----------------------------------------------------------------------------------
        ## ROS Subscribers & Publishers

        self.rgb_img_sub = rospy.Subscriber(self.rgb_topic, Image, self.rgb_img_callback)
        self.depth_pub = rospy.Publisher(self.depth_topic, Image, queue_size=1)

        #----------------------------------------------------------------------------------

    def publish_depth_img(self, depth_img, _stamp):

        # convert img to uint8
        cv2_uint16_depth_img = depth_img.astype(np.uint8)
        # assert(type(cv2_uint16_depth_img[0, 0]) == np.uint8)

        # convert opencv image to ros img msg
        ros_depth_img = self.cv_bridge.cv2_to_imgmsg(cv2_uint16_depth_img)

        # adding header to ros message
        ros_depth_img.header = Header()
        # ros_depth_img.header.stamp = rospy.Time.now()
        ros_depth_img.header.stamp = _stamp
        ros_depth_img.header.frame_id = self.frame_id
        self.depth_pub.publish(ros_depth_img)

    def compute_depth(self, color, dpthanythingv2):
        
        ## Compute depth
        depth = dpthanythingv2.infer_image(color)   # HxW depth map in meters in numpy
        depth_numpy = np.asarray(depth)             # Convert to numpy array
        depth_numpy = depth_numpy.astype(np.uint16) # Convert to uint16

        ## Visualisation
        # depth_colormap = cv2.applyColorMap(cv2.convertScaleAbs(depth_numpy, alpha=0.03), cv2.COLORMAP_JET)

        return depth_numpy
     
    def rgb_img_callback(self, ros_rgb_img_msg):
        
        # converting image to opencv image
        try:
            rgb_img_cv = self.cv_bridge.imgmsg_to_cv2(ros_rgb_img_msg, desired_encoding='passthrough')
        except CvBridgeError as e:
            print(e)

        # start_time = time.time()
        _stamp = ros_rgb_img_msg.header.stamp
        depth_numpy = self.compute_depth(rgb_img_cv, self.model)

        self.publish_depth_img(depth_numpy, _stamp)

        # print("--- %s seconds ---" % (time.time() - start_time))

if __name__ == '__main__':
    rospy.init_node("monocular_depth_estimator")

    depth_estimator = DepthAnythingV2MonocularEstimator()
    rospy.spin()


