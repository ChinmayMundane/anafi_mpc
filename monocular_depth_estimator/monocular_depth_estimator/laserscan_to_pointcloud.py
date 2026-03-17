#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
import sensor_msgs.msg as sensor_msgs
from sensor_msgs.msg import PointCloud2, LaserScan
import laser_geometry.laser_geometry as lg
import math
import numpy as np
import open3d as o3d
# import open3d_conversions - this package is not standard in ROS 2, using alternative method

class LaserScanToPointCloudNode(Node):
    def __init__(self):
        super().__init__("laserscan_to_pointcloud")
        
        self.lp = lg.LaserProjection()
        
        self.pc_pub = self.create_publisher(PointCloud2, "/estimated_noisy_cloud", 1)
        
        # parameters for camera_color_frame to base_link frame pcd transform
        self.translation = np.array([0.160, 0.032, 0.287])
        self.xyz = np.array([0.000, -0.000, 0.000])
        
        self.T = np.eye(4)
        self.T[:3, :3] = o3d.geometry.get_rotation_matrix_from_xyz(self.xyz)
        self.T[0, 3] = self.translation[0]
        self.T[1, 3] = self.translation[1]
        self.T[2, 3] = self.translation[2]
        
        self.L_max_pcd = 300
        
        self.get_logger().info("Transformation mtx: ")
        self.get_logger().info(f"\n{self.T}")
        
        self.scan_sub = self.create_subscription(
            LaserScan,
            "/estimated_depth_scan",
            self.scan_cb,
            rclpy.qos.QoSProfile(
                depth=1,
                reliability=rclpy.qos.QoSReliabilityPolicy.RELIABLE,
                durability=rclpy.qos.QoSDurabilityPolicy.TRANSIENT_LOCAL,
            )
        )
        
    def scan_cb(self, msg):
        # Restamp with current ROS clock to avoid TF cache misses from old camera timestamps
        msg.header.stamp = self.get_clock().now().to_msg()

        # convert the message of type LaserScan to a PointCloud2 msg
        pc2_msg = self.lp.projectLaser(msg)
        
        try:
            import sensor_msgs_py.point_cloud2 as pc2_py
            
            # Read points from PointCloud2
            point_generator = pc2_py.read_points(pc2_msg, field_names=("x", "y", "z"), skip_nans=True)
            points_list = list(point_generator)
            
            if len(points_list) == 0:
                return # No valid points
            
            # Repack structured tuples into a standard 2D N x 3 array
            points_arr = np.array([[p[0], p[1], p[2]] for p in points_list], dtype=np.float32)
            
            # Create Open3D PointCloud
            lidar_pcd_o3d = o3d.geometry.PointCloud()
            lidar_pcd_o3d.points = o3d.utility.Vector3dVector(points_arr)
            
            # Apply Transform
            lidar_pcd_o3d_t = lidar_pcd_o3d.transform(self.T)
            
            # Downsample
            if np.asarray(lidar_pcd_o3d_t.points).shape[0] > self.L_max_pcd:
                lidar_pcd_o3d_t = lidar_pcd_o3d_t.farthest_point_down_sample(self.L_max_pcd)
            
            # Convert back to PointCloud2
            points_t = np.asarray(lidar_pcd_o3d_t.points)
            
            header = msg.header
            header.frame_id = "base_link"
            pc2_msg_t = pc2_py.create_cloud_xyz32(header, points_t.tolist())
            
            self.pc_pub.publish(pc2_msg_t)
            
        except ImportError:
            self.get_logger().error("sensor_msgs_py not found.")
            self.pc_pub.publish(pc2_msg) # Fallback to untransformed
        except Exception as e:
            self.get_logger().error(f"Error converting pointcloud: {e}")
            self.pc_pub.publish(pc2_msg) # Fallback to untransformed

def main(args=None):
    rclpy.init(args=args)
    
    node = LaserScanToPointCloudNode()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
