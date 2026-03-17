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

        self.rgb_topic = rospy.get_param('~rgb_topic', '/camera/color/image_raw')
        self.camerainfo_topic = rospy.get_param('~camerainfo_topic', '/camera/color/camera_info')
        self.depth_topic = rospy.get_param('~depth_topic', '/camera/color/estimated_depth')
                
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

        #----------------------------------------------------------------------------------
        ## ROS Subscribers & Publishers

        self.rgb_img_sub = rospy.Subscriber(self.rgb_topic, Image, self.rgb_img_callback)
        self.camera_info_sub = rospy.Subscriber(self.camerainfo_topic, CameraInfo, self.camera_info_callback)
        self.depth_pub = rospy.Publisher(self.depth_topic, Image, queue_size=1)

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
        # Normalize depth to [0, 255] range
        # depth_normalized = (depth_output - depth_output.min()) / (depth_output.max() - depth_output.min()) * 255.0
        
        # Convert from CHW to HWC and remove batch dimension
        depth_image = depth_output.transpose(1, 2, 0).astype(np.uint8)
        
        # Resize back to original image size
        depth_resized = cv2.resize(
            depth_image, 
            (original_width, original_height), 
            interpolation=cv2.INTER_CUBIC
        )
        
        return depth_resized

    def publish_depth_img(self, depth_img):
        """Publish depth image as ROS message"""
        try:
            # Convert depth image to ROS message
            ros_depth_img = self.cv_bridge.cv2_to_imgmsg(depth_img, encoding="mono8")
            
            # Add header
            ros_depth_img.header = Header()
            ros_depth_img.header.stamp = rospy.Time.now()
            ros_depth_img.header.frame_id = self.frame_id
            
            # Publish
            self.depth_pub.publish(ros_depth_img)
            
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
            
            # Perform inference
            self.onnx_session.run_with_iobinding(binding)
            
            # Get output
            depth_output = binding.get_outputs()[0].numpy()
            
            # Postprocess depth
            depth_image = self.postprocess_depth(depth_output, original_height, original_width)
            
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
            rospy.logerr(f"CV Bridge error in callback: {e}")
            return

        # Measure inference time
        # start_time = time.time()

        # Compute depth
        depth_image = self.compute_depth(rgb_img_cv)
        
        if depth_image is not None:
            # print("--- %s seconds ---" % (time.time() - start_time))
            # inference_time = time.time() - start_time
            
            # Publish depth image
            self.publish_depth_img(depth_image)
            
            # Log timing (optional)
            
            # if rospy.get_param('~verbose_timing', False):
            
            # rospy.loginfo(f"Inference time: {inference_time:.3f} seconds")

    def camera_info_callback(self, camera_info_msg):
        """Callback for camera info messages (placeholder)"""
        # You can store camera intrinsics here if needed for metric depth conversion
        pass


if __name__ == '__main__':
    rospy.init_node("monocular_depth_estimator_onnx")

    try:
        depth_estimator = DepthAnythingONNXMonocularEstimator()
        rospy.spin()
    except Exception as e:
        rospy.logerr(f"Failed to start depth estimator: {e}")