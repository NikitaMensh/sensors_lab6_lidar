import math
import struct
from pathlib import Path

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import PointCloud2, PointField


PLY_TYPE_TO_STRUCT = {
    'char': 'b',
    'uchar': 'B',
    'int8': 'b',
    'uint8': 'B',
    'short': 'h',
    'ushort': 'H',
    'int16': 'h',
    'uint16': 'H',
    'int': 'i',
    'uint': 'I',
    'int32': 'i',
    'uint32': 'I',
    'float': 'f',
    'float32': 'f',
    'double': 'd',
    'float64': 'd',
}


def _pack_rgb_as_float(red: int, green: int, blue: int) -> float:
    """Pack three uint8 color channels into the float32 RGB layout RViz expects."""
    rgb_uint32 = (red << 16) | (green << 8) | blue
    return struct.unpack('f', struct.pack('I', rgb_uint32))[0]


def _read_ply_point_cloud(ply_path: Path):
    """Read vertex positions and optional colors from an ASCII or binary PLY file."""
    with ply_path.open('rb') as file_obj:
        format_name = None
        vertex_count = None
        vertex_properties = []
        in_vertex_element = False

        while True:
            line = file_obj.readline()
            if not line:
                raise ValueError('Unexpected end of file while reading the PLY header.')

            line_text = line.decode('ascii').strip()
            if line_text == 'end_header':
                break

            parts = line_text.split()
            if not parts:
                continue

            if parts[0] == 'format' and len(parts) >= 2:
                format_name = parts[1]
            elif parts[0] == 'element':
                in_vertex_element = len(parts) >= 3 and parts[1] == 'vertex'
                if in_vertex_element:
                    vertex_count = int(parts[2])
            elif parts[0] == 'property' and in_vertex_element:
                if len(parts) >= 3 and parts[1] != 'list':
                    vertex_properties.append((parts[2], parts[1]))
                else:
                    raise ValueError('PLY vertex list properties are not supported.')

        if format_name is None:
            raise ValueError('PLY header is missing the format declaration.')
        if vertex_count is None:
            raise ValueError('PLY header is missing the vertex element.')

        property_names = [name for name, _ in vertex_properties]
        try:
            x_idx = property_names.index('x')
            y_idx = property_names.index('y')
            z_idx = property_names.index('z')
        except ValueError as error:
            raise ValueError(
                'PLY vertex properties must include x, y, and z coordinates.'
            ) from error

        color_name_sets = [
            ('red', 'green', 'blue'),
            ('r', 'g', 'b'),
        ]
        color_indices = None
        for names in color_name_sets:
            if all(name in property_names for name in names):
                color_indices = tuple(property_names.index(name) for name in names)
                break

        points = []
        if format_name == 'ascii':
            for _ in range(vertex_count):
                values = file_obj.readline().decode('ascii').split()
                if len(values) < len(vertex_properties):
                    raise ValueError('PLY vertex row has fewer values than expected.')

                x = float(values[x_idx])
                y = float(values[y_idx])
                z = float(values[z_idx])

                if color_indices is not None:
                    red = int(float(values[color_indices[0]]))
                    green = int(float(values[color_indices[1]]))
                    blue = int(float(values[color_indices[2]]))
                else:
                    red = green = blue = 255

                points.append((x, y, z, red, green, blue))
        elif format_name in ('binary_little_endian', 'binary_big_endian'):
            endianness = '<' if format_name == 'binary_little_endian' else '>'
            try:
                struct_format = endianness + ''.join(
                    PLY_TYPE_TO_STRUCT[data_type] for _, data_type in vertex_properties
                )
            except KeyError as error:
                raise ValueError(
                    f'Unsupported PLY vertex property type: {error.args[0]}'
                ) from error
            vertex_struct = struct.Struct(struct_format)

            for _ in range(vertex_count):
                raw_vertex = file_obj.read(vertex_struct.size)
                if len(raw_vertex) != vertex_struct.size:
                    raise ValueError('PLY binary vertex data ended unexpectedly.')

                values = vertex_struct.unpack(raw_vertex)
                x = float(values[x_idx])
                y = float(values[y_idx])
                z = float(values[z_idx])

                if color_indices is not None:
                    red = int(values[color_indices[0]])
                    green = int(values[color_indices[1]])
                    blue = int(values[color_indices[2]])
                else:
                    red = green = blue = 255

                points.append((x, y, z, red, green, blue))
        else:
            raise ValueError(f'Unsupported PLY format: {format_name}')

    return points


def _build_pointcloud2(points, frame_id: str) -> PointCloud2:
    """Convert a list of xyzrgb points into a PointCloud2 message."""
    fields = [
        PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
        PointField(name='rgb', offset=12, datatype=PointField.FLOAT32, count=1),
    ]

    point_step = 16
    data = bytearray(point_step * len(points))
    for index, (x, y, z, red, green, blue) in enumerate(points):
        rgb = _pack_rgb_as_float(red, green, blue)
        struct.pack_into('<ffff', data, index * point_step, x, y, z, rgb)

    message = PointCloud2()
    message.header.frame_id = frame_id
    message.height = 1
    message.width = len(points)
    message.fields = fields
    message.is_bigendian = False
    message.point_step = point_step
    message.row_step = point_step * len(points)
    message.is_dense = all(
        math.isfinite(x) and math.isfinite(y) and math.isfinite(z)
        for x, y, z, _, _, _ in points
    )
    message.data = bytes(data)
    return message


class MapPublisher(Node):
    """Publish a combined PLY map as a PointCloud2 message for RViz."""

    def __init__(self):
        super().__init__('map_publisher')

        self.declare_parameter('ply_path', '')
        self.declare_parameter('topic_name', '/map_3d')
        self.declare_parameter('frame_id', 'map')
        self.declare_parameter('publish_rate_hz', 1.0)

        ply_path_value = self.get_parameter('ply_path').value
        topic_name = self.get_parameter('topic_name').value
        frame_id = self.get_parameter('frame_id').value
        publish_rate_hz = float(self.get_parameter('publish_rate_hz').value)

        if not ply_path_value:
            raise ValueError(
                'Parameter "ply_path" is required. '
                'Example: ros2 run lidar_tester map_publisher --ros-args '
                '-p ply_path:=/absolute/path/to/combined_map.ply'
            )

        ply_path = Path(ply_path_value).expanduser().resolve()
        if not ply_path.is_file():
            raise FileNotFoundError(f'PLY file not found: {ply_path}')

        points = _read_ply_point_cloud(ply_path)
        if not points:
            raise ValueError(f'The PLY file does not contain any vertices: {ply_path}')

        self.message = _build_pointcloud2(points, frame_id)

        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.publisher = self.create_publisher(PointCloud2, topic_name, qos_profile)

        timer_period = 1.0 / publish_rate_hz if publish_rate_hz > 0.0 else 1.0
        self.timer = self.create_timer(timer_period, self.publish_map)
        self.publish_map()

        self.get_logger().info(
            f'Loaded {len(points)} points from {ply_path} and publishing on {topic_name} '
            f'with frame_id="{frame_id}".'
        )

    def publish_map(self):
        self.message.header.stamp = self.get_clock().now().to_msg()
        self.publisher.publish(self.message)


def main(args=None):
    rclpy.init(args=args)
    node = None

    try:
        node = MapPublisher()
        rclpy.spin(node)
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
