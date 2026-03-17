#!/usr/bin/env python3

import os
import cv2
import onnxruntime as ort

import numpy as np
import time

from ament_index_python.packages import get_package_share_directory
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy
from std_msgs.msg import Header
from sensor_msgs.msg import Image, PointCloud2, CameraInfo
from cv_bridge import CvBridge, CvBridgeError
from depth_anything_tensorrt.dpt.dpt import DptTrtInference
from PIL import Image as PILImage

class DepthAnythingONNXMonocularEstimator(Node):
    def __init__(self):
        super().__init__("monocular_depth_estimator_trt")
        
        #----------------------------------------------------------------------------------
        ## Topics

        self.declare_parameter('rgb_topic', '/camera/color/image_decompressed')
        self.declare_parameter('camerainfo_topic', '/camera/color/camera_info')
        self.declare_parameter('depth_topic', '/camera/color/estimated/depth')
        self.declare_parameter('estimated_camerainfo_topic', '/camera/color/estimated/camera_info')
        self.declare_parameter('frame_id', 'camera_color_optical_frame')

        self.rgb_topic = self.get_parameter('rgb_topic').value
        self.camerainfo_topic = self.get_parameter('camerainfo_topic').value
        self.depth_topic = self.get_parameter('depth_topic').value
        self.estimated_camerainfo_topic = self.get_parameter('estimated_camerainfo_topic').value
        self.frame_id = self.get_parameter('frame_id').value
        
        #----------------------------------------------------------------------------------
        ## ONNX Model Configuration

        # Get model path parameter
        self.declare_parameter('model_path', '')
        self.model_path = self.get_parameter('model_path').value
        
        if not self.model_path:
            # Default path in the package using the user specified engine
            package_path = get_package_share_directory('monocular_depth_estimator')
            # Using the absolute path derived from user input
            self.model_path = "/home/ims/monompc/src/monocular_depth_estimator/src/depth-anything-tensorrt/checkpoints/depth_anything_v2_metric_hypersim_vits.engine"
        
        # Inference parameters
        self.declare_parameter('inference_height', 518)
        self.declare_parameter('inference_width', 518)
        self.declare_parameter('device', 'cuda')
        
        self.inference_height = self.get_parameter('inference_height').value
        self.inference_width = self.get_parameter('inference_width').value
        self.device = self.get_parameter('device').value
        
        # Ensure dimensions are multiples of 14
        if self.inference_height % 14 != 0:
            self.get_logger().warn(f"inference_height ({self.inference_height}) is not a multiple of 14. Adjusting to {(self.inference_height // 14) * 14}")
            self.inference_height = (self.inference_height // 14) * 14
        
        if self.inference_width % 14 != 0:
            self.get_logger().warn(f"inference_width ({self.inference_width}) is not a multiple of 14. Adjusting to {(self.inference_width // 14) * 14}")
            self.inference_width = (self.inference_width // 14) * 14

        # Initialize ONNX session
        self.init_trt_session()

        self.cv_bridge = CvBridge() ## cv-bridge
        
        # Store camera info - it doesn't change during runtime
        self.camera_info = None
        
        # Flag to track if we've received camera info
        self.camera_info_received = False
        
        #----------------------------------------------------------------------------------
        ## First get the camera info
        
        self.get_logger().info("Waiting for camera info message...")
        
        # Set up a subscriber to get it when available
        self.camera_info_sub = self.create_subscription(
            CameraInfo,
            self.camerainfo_topic, 
            self.camera_info_callback,
            1
        )

        #----------------------------------------------------------------------------------
        ## ROS Subscribers & Publishers
        
        # Publishers
        self.depth_pub = self.create_publisher(Image, self.depth_topic, 1)
        self.camera_info_pub = self.create_publisher(CameraInfo, self.estimated_camerainfo_topic, 1)

        # Main RGB image subscriber
        self.rgb_img_sub = self.create_subscription(
            Image,
            self.rgb_topic, 
            self.rgb_img_callback,
            1
        )
        
        self.get_logger().info(f"Depth Anything TRT node initialized with model: {self.model_path}")
        self.get_logger().info(f"Inference size: {self.inference_width}x{self.inference_height}, Device: {self.device}")

        #----------------------------------------------------------------------------------

    def init_trt_session(self):
        if not os.path.exists(self.model_path):
            self.get_logger().error(f"Model file not found: {self.model_path}")
            return

        try:
            self.dpt = DptTrtInference(self.model_path, 1, (518, 518), (720, 1280), metric=True)
            self.get_logger().info(f"TRT engine initialized successfully")

            
        except Exception as e:
            self.get_logger().error(f"Failed to initialize trt session: {e}")
            self.dpt = None

    def msg_to_pil(self, msg: Image) -> PILImage.Image:
        img = np.frombuffer(msg.data, dtype=np.uint8).reshape(
            msg.height, msg.width, -1)
        pil_image = PILImage.fromarray(img)
        return pil_image

    def preprocess_image(self, msg):
        img = self.msg_to_pil(msg)
        img = np.transpose(img, (2, 0, 1))
        img = img[None]
        return img

    def postprocess_depth(self, depth_output):
        """Postprocess depth output - returns raw metric depth in meters"""
        if hasattr(depth_output, 'cpu'):
            depth_raw = depth_output.squeeze().cpu().numpy()
        else:
            depth_raw = depth_output.squeeze()
        return depth_raw

    def publish_depth_img(self, depth_img, timestamp):
        """Publish depth image and camera info with matched timestamps"""
        try:
            ros_depth_img = self.cv_bridge.cv2_to_imgmsg(depth_img.astype(np.float32), encoding="32FC1")
            
            ros_depth_img.header = Header()
            ros_depth_img.header.stamp = timestamp
            ros_depth_img.header.frame_id = self.frame_id
            
            self.depth_pub.publish(ros_depth_img)
            
            if self.camera_info_received:
                camera_info_copy = CameraInfo()
                camera_info_copy.header.stamp = timestamp
                camera_info_copy.header.frame_id = self.frame_id
                
                # Copy values
                camera_info_copy.height = self.camera_info.height
                camera_info_copy.width = self.camera_info.width
                camera_info_copy.distortion_model = self.camera_info.distortion_model
                camera_info_copy.d = self.camera_info.d
                camera_info_copy.k = self.camera_info.k
                camera_info_copy.r = self.camera_info.r
                camera_info_copy.p = self.camera_info.p
                camera_info_copy.binning_x = self.camera_info.binning_x
                camera_info_copy.binning_y = self.camera_info.binning_y
                camera_info_copy.roi = self.camera_info.roi
                
                self.camera_info_pub.publish(camera_info_copy)
            
        except CvBridgeError as e:
            self.get_logger().error(f"CV Bridge error: {e}")

    def compute_depth(self, color_image):
        """Compute depth using TRT model"""
        if self.dpt is None:
            self.get_logger().error("TRT session not initialized")
            return None
        
        try:
            start_time = time.time()
            
            input_tensor = self.preprocess_image(color_image)
            depth_output = self.dpt(input_tensor)
            depth_image = self.postprocess_depth(depth_output)
            
            end_time = time.time()
            inf_time = (end_time - start_time) * 1000.0  # ms
            
            self.get_logger().info(f"Depth Inference Time: {inf_time:.2f} ms")
            
            return depth_image
            
        except Exception as e:
            self.get_logger().error(f"Error during depth computation: {e}")
            return None
     
    def rgb_img_callback(self, ros_rgb_img_msg):
        """Callback for RGB image messages"""
        depth_image = self.compute_depth(ros_rgb_img_msg)
        
        if depth_image is not None:
            self.publish_depth_img(depth_image, ros_rgb_img_msg.header.stamp)

    def camera_info_callback(self, camera_info_msg):
        """Callback for camera info messages (only called once if not initially received)"""
        if not self.camera_info_received:
            self.camera_info = camera_info_msg
            self.camera_info_received = True
            self.get_logger().info("Camera info received successfully")
            
            # Note: in rclpy, we could destroy the subscription, but keeping it
            # inactive is safer. We'll simply ignore future messages by checking the flag.
            
def main(args=None):
    rclpy.init(args=args)

    try:
        depth_estimator = DepthAnythingONNXMonocularEstimator()
        rclpy.spin(depth_estimator)
    except Exception as e:
        print(f"Failed to start depth estimator: {e}")
    finally:
        depth_estimator.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()