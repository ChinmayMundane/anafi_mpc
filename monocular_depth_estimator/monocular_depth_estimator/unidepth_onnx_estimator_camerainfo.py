#!/usr/bin/env python3

import os
import rospy
import cv2
import onnxruntime as ort

import numpy as np
import time

import rospkg
from std_msgs.msg import Header
from sensor_msgs.msg import Image, PointCloud2, CameraInfo
from cv_bridge import CvBridge, CvBridgeError
from Unidepthdir.unidepth.UniDepth import UniDepth, colorize_map

class UnidepthONNXMonocularEstimator:
    def __init__(self):
        
        #----------------------------------------------------------------------------------
        ## Topics

        self.rgb_topic = rospy.get_param('~rgb_topic', '/camera/color/image_decompressed')
        self.camerainfo_topic = rospy.get_param('~camerainfo_topic', '/camera/color/camera_info')
        self.depth_topic = rospy.get_param('~depth_topic', '/camera/color/estimated/depth')
                
        self.frame_id = rospy.get_param("~frame_id", "camera_color_optical_frame")
        
        #----------------------------------------------------------------------------------
        ## ONNX Model Configuration

        # Get model path parameter
        self.model_path = rospy.get_param('~model_path', '')
        if not self.model_path:
            # Default path in the package
            rp = rospkg.RosPack()
            package_path = rp.get_path('monocular_depth_estimator')
            self.model_path = os.path.join(package_path, "src/Unidepthdir/models", "unidepthv2_vits14_simp.onnx")

        # Initialize UniDepth model
        self.unidepth = UniDepth(self.model_path)

        self.cv_bridge = CvBridge() ## cv-bridge
        
        # Store camera info - it doesn't change during runtime
        self.camera_info = None
        
        # Flag to track if we've received camera info
        self.camera_info_received = False
        
        #----------------------------------------------------------------------------------
        ## First get the camera info (only once)
        
        rospy.loginfo("Waiting for camera info message...")
        self.camera_info = rospy.wait_for_message(self.camerainfo_topic, CameraInfo, timeout=10.0)
        
        if self.camera_info is not None:
            self.camera_info_received = True
            rospy.loginfo("Camera info received successfully")
        else:
            rospy.logwarn("Timeout waiting for camera info. Will try to get it later.")
            # Set up a subscriber to get it when available
            self.camera_info_sub = rospy.Subscriber(
                self.camerainfo_topic, 
                CameraInfo, 
                self.camera_info_callback,
                queue_size=1
            )

        #----------------------------------------------------------------------------------
        ## ROS Subscribers & Publishers
        
        # Main RGB image subscriber
        self.rgb_img_sub = rospy.Subscriber(
            self.rgb_topic, 
            Image, 
            self.rgb_img_callback,
            queue_size=1
        )
        
        # Publishers
        self.depth_pub = rospy.Publisher(self.depth_topic, Image, queue_size=1)
        self.camera_info_pub = rospy.Publisher("/camera/color/estimated/camera_info", CameraInfo, queue_size=1)

        rospy.loginfo(f"UniDepth ONNX node initialized with model: {self.model_path}")
        #----------------------------------------------------------------------------------

    def publish_depth_img(self, depth_img, timestamp):
        """Publish depth image and camera info with matched timestamps"""
        try:
            # Convert depth image to ROS message as 32FC1 (float) format
            # This is the format expected by depthimg_to_laserscan
            ros_depth_img = self.cv_bridge.cv2_to_imgmsg(depth_img, encoding="32FC1")
            
            # Add header with synchronized timestamp
            ros_depth_img.header = Header()
            ros_depth_img.header.stamp = timestamp
            ros_depth_img.header.frame_id = self.frame_id
            
            # Publish depth image
            self.depth_pub.publish(ros_depth_img)
            
            # Publish camera info with matching timestamp if available
            if self.camera_info_received:
                # Create a copy of camera info to modify timestamp
                camera_info_copy = CameraInfo()
                camera_info_copy = self.camera_info
                camera_info_copy.header.stamp = timestamp
                camera_info_copy.header.frame_id = self.frame_id
                self.camera_info_pub.publish(camera_info_copy)
            
        except CvBridgeError as e:
            rospy.logerr(f"CV Bridge error: {e}")
     
    def rgb_img_callback(self, ros_rgb_img_msg):
        # Convert ROS image to OpenCV
        try:
            rgb_img_cv = self.cv_bridge.imgmsg_to_cv2(ros_rgb_img_msg, desired_encoding='bgr8')
        except CvBridgeError as e:
            rospy.logerr(f"CV Bridge error in RGB callback: {e}")
            return
        # print("HERE!!")
        # start_time = time.time()
        # Compute depth
        depth_image, _, _ = self.unidepth(rgb_img_cv)

        # print("--- %s seconds ---" % (time.time() - start_time))
        # rospy.loginfo("--- {} seconds ---".format(time.time() - start_time))

        if depth_image is not None:
            # Publish depth image with same timestamp as input
            self.publish_depth_img(depth_image, ros_rgb_img_msg.header.stamp)

    def camera_info_callback(self, camera_info_msg):
        """(only called once if not initially received)"""
        if not self.camera_info_received:
            self.camera_info = camera_info_msg
            self.camera_info_received = True
            rospy.loginfo("Camera info received successfully")
            # Unsubscribe after receiving the info to save resources
            self.camera_info_sub.unregister()


if __name__ == '__main__':
    rospy.init_node("monocular_depth_estimator_onnx")

    try:
        depth_estimator = UnidepthONNXMonocularEstimator()
        rospy.spin()
    except Exception as e:
        rospy.logerr(f"Failed to start depth estimator: {e}")