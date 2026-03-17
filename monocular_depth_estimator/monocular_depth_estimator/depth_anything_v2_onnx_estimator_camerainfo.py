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
            self.model_path = os.path.join(package_path, "src/DepthAnythingV2dir/checkpoints", "depth_anything_v2_vits_indoor_dynamic.onnx")
        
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
        self.init_onnx_session()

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

        rospy.loginfo(f"Depth Anything ONNX node initialized with model: {self.model_path}")
        rospy.loginfo(f"Inference size: {self.inference_width}x{self.inference_height}, Device: {self.device}")

        #----------------------------------------------------------------------------------

    def init_onnx_session(self):
        """Initialize ONNX Runtime session"""
        if not os.path.exists(self.model_path):
            rospy.logerr(f"Model file not found: {self.model_path}")
            return

        try:
            sess_options = ort.SessionOptions()
            sess_options.enable_profiling = False
            
            # Set up providers based on device
            providers = ["CPUExecutionProvider"]
            if self.device.lower() == 'cuda' and 'CUDAExecutionProvider' in ort.get_available_providers():
                providers.insert(0, "CUDAExecutionProvider")
                rospy.loginfo("Using CUDA for inference")
            else:
                rospy.loginfo("Using CPU for inference")
            
            self.onnx_session = ort.InferenceSession(
                self.model_path, 
                sess_options=sess_options, 
                providers=providers
            )
            
            # Get input/output names
            self.ort_input_name = self.onnx_session.get_inputs()[0].name
            self.ort_output_name = self.onnx_session.get_outputs()[0].name
            
            rospy.loginfo(f"ONNX session initialized successfully")
            rospy.loginfo(f"Input name: {self.ort_input_name}, Output name: {self.ort_output_name}")
            
        except Exception as e:
            rospy.logerr(f"Failed to initialize ONNX session: {e}")
            self.onnx_session = None

    def preprocess_image(self, image):
        """Preprocess image for ONNX inference"""
        # Convert BGR to RGB and normalize to [0, 1]
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) / 255.0
        
        # Resize to inference size
        image_resized = cv2.resize(
            image_rgb, 
            (self.inference_width, self.inference_height), 
            interpolation=cv2.INTER_CUBIC
        )
        
        # Normalize using ImageNet statistics
        image_normalized = (image_resized - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
        
        # Convert to CHW format and add batch dimension
        image_tensor = image_normalized.transpose(2, 0, 1)[None].astype(np.float32)
        
        return image_tensor

    def postprocess_depth(self, depth_output, original_height, original_width):
        """Postprocess depth output from ONNX model"""
        # Get raw depth values - keep as float for metric conversion
        depth_raw = depth_output
        # print("Depth stats:", np.min(depth_raw), np.max(depth_raw), np.mean(depth_raw))
        # Normalize values to a realistic depth range in meters (0.1-10m is a common range)
        # The exact normalization depends on your use case and model output characteristics
        # depth_in_meters = 0.1 + (depth_raw - depth_raw.min()) / (depth_raw.max() - depth_raw.min()) * 9.9
        
        # Convert from CHW to HWC and remove batch dimension
        depth_image_float = depth_raw.transpose(1, 2, 0)
        
        # Resize back to original image size
        depth_resized = cv2.resize(
            depth_image_float, 
            (original_width, original_height), 
            interpolation=cv2.INTER_CUBIC
        )
        
        # Return as float image (will be encoded as 32FC1 in publish_depth_img)
        return depth_resized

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

    def compute_depth(self, color_image):
        """Compute depth using ONNX model"""
        if self.onnx_session is None:
            rospy.logerr("ONNX session not initialized")
            return None
        
        try:
            # Get original image dimensions
            original_height, original_width = color_image.shape[:2]
            
            # Preprocess image
            input_tensor = self.preprocess_image(color_image)
            
            # Run inference using IO binding for better performance
            binding = self.onnx_session.io_binding()
            binding.bind_cpu_input(self.ort_input_name, input_tensor)
            binding.bind_output(self.ort_output_name, self.device.lower())
            
            # Start timing
            start_time = time.time()
            
            # Perform inference
            self.onnx_session.run_with_iobinding(binding)
            
            # End timing
            # inference_time = time.time() - start_time
            rospy.loginfo("--- {} seconds ---".format(time.time() - start_time))
            # Get output
            depth_output = binding.get_outputs()[0].numpy()
            
            # Postprocess depth
            depth_image = self.postprocess_depth(depth_output, original_height, original_width)
            
            # Log timing information
            # if rospy.get_param('~verbose_timing', False):
            #     rospy.loginfo(f"Inference time: {inference_time:.4f} seconds")
            
            return depth_image
            
        except Exception as e:
            rospy.logerr(f"Error during depth computation: {e}")
            return None
     
    def rgb_img_callback(self, ros_rgb_img_msg):
        """Callback for RGB image messages"""
        # Convert ROS image to OpenCV
        try:
            rgb_img_cv = self.cv_bridge.imgmsg_to_cv2(ros_rgb_img_msg, desired_encoding='bgr8')
        except CvBridgeError as e:
            rospy.logerr(f"CV Bridge error in RGB callback: {e}")
            return

        # Compute depth
        depth_image = self.compute_depth(rgb_img_cv)
        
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