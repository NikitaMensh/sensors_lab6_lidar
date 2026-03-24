import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

import numpy as np
import open3d as o3d

from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from visualization_msgs.msg import Marker, MarkerArray


class PlaneDetector(Node):

    def __init__(self):
        super().__init__("plane_detector")

        self.declare_parameter("input_topic", "/livox/lidar")
        self.declare_parameter("voxel_size", 0.05)
        self.declare_parameter("distance_threshold", 0.02)
        self.declare_parameter("ransac_n", 3)
        self.declare_parameter("num_iterations", 1000)
        self.declare_parameter("max_planes", 5)
        self.declare_parameter("min_inlier_ratio", 0.05)
        self.declare_parameter("min_plane_points", 50)
        self.declare_parameter("floor_normal_z_threshold", 0.8)
        self.declare_parameter("marker_alpha", 0.35)
        self.declare_parameter("marker_min_thickness", 0.05)

        self.input_topic = self.get_parameter("input_topic").value
        self.voxel_size = self.get_parameter("voxel_size").value
        self.distance_threshold = self.get_parameter("distance_threshold").value
        self.ransac_n = self.get_parameter("ransac_n").value
        self.num_iterations = self.get_parameter("num_iterations").value
        self.max_planes = self.get_parameter("max_planes").value
        self.min_inlier_ratio = self.get_parameter("min_inlier_ratio").value
        self.min_plane_points = self.get_parameter("min_plane_points").value
        self.floor_normal_z_threshold = self.get_parameter("floor_normal_z_threshold").value
        self.marker_alpha = self.get_parameter("marker_alpha").value
        self.marker_min_thickness = self.get_parameter("marker_min_thickness").value

        self.sub = self.create_subscription(
            PointCloud2,
            self.input_topic,
            self.lidar_callback,
            qos_profile_sensor_data,
        )

        self.marker_pub = self.create_publisher(MarkerArray, "/planes/markers", 10)
        self.floor_pub = self.create_publisher(PointCloud2, "/planes/floor", qos_profile_sensor_data)
        self.wall_pub = self.create_publisher(PointCloud2, "/planes/walls", qos_profile_sensor_data)
        self.obj_pub = self.create_publisher(PointCloud2, "/planes/objects", qos_profile_sensor_data)

        self.get_logger().info(f"Plane detector node started, listening on {self.input_topic}")

    @staticmethod
    def ensure_xyz_array(points):
        points = np.asarray(points)
        if points.size == 0:
            return np.empty((0, 3), dtype=np.float32)

        if points.dtype.names is not None:
            if not all(axis in points.dtype.names for axis in ("x", "y", "z")):
                raise ValueError("Structured point cloud data must contain x, y, z fields")
            points = np.column_stack((points["x"], points["y"], points["z"]))

        return np.asarray(points, dtype=np.float32).reshape(-1, 3)

    def pointcloud2_to_xyz(self, cloud_msg):
        if hasattr(point_cloud2, "read_points_numpy"):
            try:
                return self.ensure_xyz_array(
                    point_cloud2.read_points_numpy(
                        cloud_msg,
                        field_names=("x", "y", "z"),
                        skip_nans=True,
                    )
                )
            except:
                pass

        return self.ensure_xyz_array(
            list(point_cloud2.read_points(cloud_msg, field_names=("x", "y", "z"), skip_nans=True))
        )

    def xyz_to_pointcloud2(self, points, header):
        return point_cloud2.create_cloud_xyz32(header, self.ensure_xyz_array(points))

    @staticmethod
    def rotation_matrix_to_quaternion(rotation):
        trace = np.trace(rotation)

        if trace > 0.0:
            s = 2.0 * np.sqrt(trace + 1.0)
            qw = 0.25 * s
            qx = (rotation[2, 1] - rotation[1, 2]) / s
            qy = (rotation[0, 2] - rotation[2, 0]) / s
            qz = (rotation[1, 0] - rotation[0, 1]) / s
        elif rotation[0, 0] > rotation[1, 1] and rotation[0, 0] > rotation[2, 2]:
            s = 2.0 * np.sqrt(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2])
            qw = (rotation[2, 1] - rotation[1, 2]) / s
            qx = 0.25 * s
            qy = (rotation[0, 1] + rotation[1, 0]) / s
            qz = (rotation[0, 2] + rotation[2, 0]) / s
        elif rotation[1, 1] > rotation[2, 2]:
            s = 2.0 * np.sqrt(1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2])
            qw = (rotation[0, 2] - rotation[2, 0]) / s
            qx = (rotation[0, 1] + rotation[1, 0]) / s
            qy = 0.25 * s
            qz = (rotation[1, 2] + rotation[2, 1]) / s
        else:
            s = 2.0 * np.sqrt(1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1])
            qw = (rotation[1, 0] - rotation[0, 1]) / s
            qx = (rotation[0, 2] + rotation[2, 0]) / s
            qy = (rotation[1, 2] + rotation[2, 1]) / s
            qz = 0.25 * s

        norm = np.linalg.norm([qx, qy, qz, qw])
        return qx / norm, qy / norm, qz / norm, qw / norm

    def build_plane_marker(self, header, marker_id, plane_cloud, color):
        marker = Marker()
        marker.header = header
        marker.ns = "planes"
        marker.id = marker_id
        marker.type = Marker.CUBE
        marker.action = Marker.ADD

        bbox = plane_cloud.get_oriented_bounding_box()
        extent = np.maximum(np.asarray(bbox.extent, dtype=np.float32), self.marker_min_thickness)
        qx, qy, qz, qw = self.rotation_matrix_to_quaternion(np.asarray(bbox.R))

        marker.pose.position.x = float(bbox.center[0])
        marker.pose.position.y = float(bbox.center[1])
        marker.pose.position.z = float(bbox.center[2])
        marker.pose.orientation.x = float(qx)
        marker.pose.orientation.y = float(qy)
        marker.pose.orientation.z = float(qz)
        marker.pose.orientation.w = float(qw)

        marker.scale.x = float(extent[0])
        marker.scale.y = float(extent[1])
        marker.scale.z = float(extent[2])

        marker.color.r = color[0]
        marker.color.g = color[1]
        marker.color.b = color[2]
        marker.color.a = float(self.marker_alpha)

        return marker

    def extract_planes(self, point_cloud):
        remaining = point_cloud
        total_points = len(point_cloud.points)
        planes = []

        for _ in range(self.max_planes):
            if len(remaining.points) < self.min_plane_points:
                break

            plane_model, inliers = remaining.segment_plane(
                distance_threshold=self.distance_threshold,
                ransac_n=self.ransac_n,
                num_iterations=self.num_iterations,
            )

            if len(inliers) < self.min_plane_points:
                break

            if len(inliers) / total_points < self.min_inlier_ratio:
                break

            plane_cloud = remaining.select_by_index(inliers)
            remaining = remaining.select_by_index(inliers, invert=True)
            planes.append((plane_model, plane_cloud))

        return planes, remaining

    def lidar_callback(self, msg):
        points = self.pointcloud2_to_xyz(msg)
        if points.size == 0:
            return

        point_cloud = o3d.geometry.PointCloud()
        point_cloud.points = o3d.utility.Vector3dVector(points)
        point_cloud = point_cloud.voxel_down_sample(self.voxel_size)

        if len(point_cloud.points) == 0:
            return

        planes, remaining = self.extract_planes(point_cloud)

        floor_points = []
        wall_points = []

        marker_array = MarkerArray()
        clear_marker = Marker()
        clear_marker.header = msg.header
        clear_marker.ns = "planes"
        clear_marker.action = Marker.DELETEALL
        marker_array.markers.append(clear_marker)

        for marker_id, (model, plane_cloud) in enumerate(planes):
            a, b, c, _ = model
            normal = np.array([a, b, c], dtype=np.float32)
            normal /= np.linalg.norm(normal)

            plane_points = self.ensure_xyz_array(np.asarray(plane_cloud.points))

            if abs(normal[2]) >= self.floor_normal_z_threshold:
                floor_points.append(plane_points)
                color = (0.0, 1.0, 0.0)
            else:
                wall_points.append(plane_points)
                color = (1.0, 0.0, 0.0)

            marker_array.markers.append(self.build_plane_marker(msg.header, marker_id, plane_cloud, color))

        floor_cloud = np.vstack(floor_points) if floor_points else np.empty((0, 3), dtype=np.float32)
        wall_cloud = np.vstack(wall_points) if wall_points else np.empty((0, 3), dtype=np.float32)
        object_cloud = self.ensure_xyz_array(np.asarray(remaining.points))

        self.floor_pub.publish(self.xyz_to_pointcloud2(floor_cloud, msg.header))
        self.wall_pub.publish(self.xyz_to_pointcloud2(wall_cloud, msg.header))
        self.obj_pub.publish(self.xyz_to_pointcloud2(object_cloud, msg.header))
        self.marker_pub.publish(marker_array)


def main(args=None):
    rclpy.init(args=args)

    node = PlaneDetector()

    rclpy.spin(node)

    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
