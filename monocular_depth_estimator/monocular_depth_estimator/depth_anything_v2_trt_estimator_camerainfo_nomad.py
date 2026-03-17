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
from depth_anything_tensorrt.dpt.dpt import DptTrtInference
from PIL import Image as PILImage

class DepthAnythingONNXMonocularEstimator:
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
            self.model_path = os.path.join(package_path, "src/depth_anything_tensorrt/checkpoints", "nomad.trt")
        
        # Inference parameters
        self.inference_height = rospy.get_param('~inference_height', 518)
        self.inference_width = rospy.get_param('~inference_width', 518)
        self.device = rospy.get_param('~device', 'cuda')  # 'cuda' or 'cpu'
        
        # Ensure dimensions are multiples of 14
        if self.inference_height % 14 != 0:
            rospy.logwarn(f"inference_height ({self.inference_height}) is not a multiple of 14. Adjusting to {(self.inference_height // 14) * 14}")
            self.inference_height = (self.inference_height // 14) * 14
        
        if self.inference_width % 14 != 0:
            rospy.logwarn(f"inference_width ({self.inference_width}) is not a multiple of 14. Adjusting to {(self.inference_width // 14) * 14}")
            self.inference_width = (self.inference_width // 14) * 14

        # Initialize ONNX session
        self.init_trt_session()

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
        
        # Publishers
        self.depth_pub = rospy.Publisher(self.depth_topic, Image, queue_size=1)
        self.camera_info_pub = rospy.Publisher("/camera/color/estimated/camera_info", CameraInfo, queue_size=1)

        # Main RGB image subscriber
        self.rgb_img_sub = rospy.Subscriber(
            self.rgb_topic, 
            Image, 
            self.rgb_img_callback,
            queue_size=1
        )
        
        rospy.loginfo(f"Depth Anything ONNX node initialized with model: {self.model_path}")
        rospy.loginfo(f"Inference size: {self.inference_width}x{self.inference_height}, Device: {self.device}")

        #----------------------------------------------------------------------------------

    def init_trt_session(self):
        if not os.path.exists(self.model_path):
            rospy.logerr(f"Model file not found: {self.model_path}")
            return

        try:
            self.dpt = DptTrtInference(self.model_path, 1, (480, 640) , (480, 640) )
            rospy.loginfo(f"TRT engine initialized successfully")

            
        except Exception as e:
            rospy.logerr(f"Failed to initialize trt session: {e}")
            self.dpt = None

    def msg_to_pil(self, msg: Image) -> PILImage.Image:
        img = np.frombuffer(msg.data, dtype=np.uint8).reshape(
            msg.height, msg.width, -1)
        pil_image = PILImage.fromarray(img)
        return pil_image

    def preprocess_image(self, msg):
        # image = image / 255.0

        # image_resized = cv2.resize(
        #     image, 
        #     (self.inference_width, self.inference_height), 
        #     interpolation=cv2.INTER_CUBIC
        # )
        img = self.msg_to_pil(msg)
        img = np.transpose(img, (2, 0, 1))
        # img = img / 255.0
        img = img[None]
        # print(img.shape[2:])
        return img

    def postprocess_depth(self, depth_output):
        """Postprocess depth output"""
        # Get raw depth values - keep as float for metric conversion
        
        depth_raw = depth_output.squeeze().cpu().numpy()#.astype(np.uint8)
        
        # Resize back to original image size
        # depth_resized = cv2.resize(
        #     depth_raw, 
        #     (original_width, original_height), 
        #     interpolation=cv2.INTER_CUBIC
        # )
        # print(depth_raw.shape)
        # print("Depth stats:", np.min(depth_raw), np.max(depth_raw), np.mean(depth_raw))

        # Return as float image (will be encoded as 32FC1 in publish_depth_img)
        return depth_raw

    def publish_depth_img(self, depth_img, timestamp):
        """Publish depth image and camera info with matched timestamps"""
        try:
            # Convert depth image to ROS message as 32FC1 (float) format
            # This is the format expected by depthimg_to_laserscan
            ros_depth_img = self.cv_bridge.cv2_to_imgmsg(depth_img.astype(np.float32), encoding="32FC1")
            
            ros_depth_img.header = Header()
            ros_depth_img.header.stamp = timestamp
            ros_depth_img.header.frame_id = self.frame_id
            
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

    def compute_depth(self, color_image):
        """Compute depth using TRT model"""
        if self.dpt is None:
            rospy.logerr("TRT session not initialized")
            return None
        
        try:
            # Get original image dimensions
            # original_height, original_width = color_image.shape[:2]
            
            # Preprocess image
            input_tensor = self.preprocess_image(color_image)
            # input_tensor.setflags(write=1)
            # img = torch.as_tensor(img, device=self._device)
            # Start timing
            # start_time = time.time()

            depth_output = self.dpt(input_tensor)
            
            # # End timing
            # inference_time = time.time() - start_time
            
            # # Postprocess depth
            depth_image = self.postprocess_depth(depth_output)
            
            # Log timing information
            # if rospy.get_param('~verbose_timing', False):
            # print(f"Inference time: {inference_time:.4f} seconds")
            
            return depth_image
            
        except Exception as e:
            rospy.logerr(f"Error during depth computation: {e}")
            return None
     
    def rgb_img_callback(self, ros_rgb_img_msg):
        """Callback for RGB image messages"""
        # Convert ROS image to OpenCV
        # try:
        #     rgb_img_cv = self.cv_bridge.imgmsg_to_cv2(ros_rgb_img_msg, desired_encoding = 'rgb8')
        # except CvBridgeError as e:
        #     rospy.logerr(f"CV Bridge error in RGB callback: {e}")
        #     return
        
        # Compute depth
        depth_image = self.compute_depth(ros_rgb_img_msg)
        
        

        if depth_image is not None:
            # Publish depth image with same timestamp as input
            self.publish_depth_img(depth_image, ros_rgb_img_msg.header.stamp)

        

    def camera_info_callback(self, camera_info_msg):
        """Callback for camera info messages (only called once if not initially received)"""
        if not self.camera_info_received:
            self.camera_info = camera_info_msg
            self.camera_info_received = True
            rospy.loginfo("Camera info received successfully")
            # Unsubscribe after receiving the info to save resources
            self.camera_info_sub.unregister()


if __name__ == '__main__':
    rospy.init_node("monocular_depth_estimator_onnx")

    try:
        depth_estimator = DepthAnythingONNXMonocularEstimator()
        rospy.spin()
    except Exception as e:
        rospy.logerr(f"Failed to start depth estimator: {e}")