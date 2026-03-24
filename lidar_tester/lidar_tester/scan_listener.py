import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan

class LidarListener(Node):
    def __init__(self):
        super().__init__('lidar_listener')
        self.subscription = self.create_subscription(
            LaserScan,
            '/scan',
            self.listener_callback,
            10
        )

    def listener_callback(self, msg: LaserScan):
        ranges = list(msg.ranges)
        valid_ranges = [r for r in ranges if r < float('inf')]
        if not valid_ranges:
            self.get_logger().info("No obstacles detected.")
            return
        min_dist = min(valid_ranges)
        self.get_logger().info(f"Min Distance: {min_dist:.2f} m")

def main(args=None):
    rclpy.init(args=args)
    node = LidarListener()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()