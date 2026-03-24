import numpy as np
from pathlib import Path
from scipy.spatial import KDTree
import open3d as o3d
import matplotlib.pyplot as plt
import time


def visualize_point_cloud(cloud, output_html='point_cloud_view.html', point_size=2):
    """Show a point cloud in the browser using Open3D Plotly output."""
    if isinstance(cloud, (str, Path)):
        cloud = o3d.io.read_point_cloud(str(cloud))

    figure = o3d.visualization.draw_plotly([cloud])
    figure.update_traces(marker={"size": point_size})
    figure.write_html(str(output_html), auto_open=True)
    return figure


def find_correspondences(source_points, target_tree, max_dist, trim_fraction=0.7):
    """
    For each point in source, find the nearest neighbor in target.

    Args:
        source_points: (N, 3) array
        target_tree: KDTree built from target points
        max_dist: maximum correspondence distance

    Returns:
        src_idx: indices of source points with valid correspondences
        tgt_idx: indices of corresponding target points
        distances: distances of retained correspondences
    """
    distances, indices = target_tree.query(source_points)
    valid = distances <= max_dist
    tgt_indices_valid = indices[valid]
    src_indices_valid = np.where(valid)[0]
    valid_distances = distances[valid]

    if len(valid_distances) == 0:
        return np.array([], dtype=int), np.array([], dtype=int), np.array([])

    keep_count = max(3, int(np.ceil(trim_fraction * len(valid_distances))))
    keep_order = np.argsort(valid_distances)[:keep_count]

    return (
        src_indices_valid[keep_order],
        tgt_indices_valid[keep_order],
        valid_distances[keep_order],
    )


def compute_rigid_transform(src_points, tgt_points):
    """
    Compute optimal rotation R and translation t using SVD.
    Minimizes: sum ||R @ src_i + t - tgt_i||^2

    Args:
        src_points: (M, 3) matched source points
        tgt_points: (M, 3) matched target points

    Returns:
        R: (3, 3) rotation matrix
        t: (3,) translation vector
    """
    # Step 1: Compute centroids
    centroid_src = np.mean(src_points, axis=0)
    centroid_tgt = np.mean(tgt_points, axis=0)

    # Step 2: Center the points
    src_centered = src_points - centroid_src
    tgt_centered = tgt_points - centroid_tgt

    # Step 3: Compute cross-covariance matrix H
    H = src_centered.T @ tgt_centered

    # Step 4: SVD of H
    U, S, Vt = np.linalg.svd(H)

    # Step 5: Compute rotation
    R = Vt.T @ U.T
    # Handle reflection case: 
    if np.linalg.det(R) < 0: 
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    # Step 6: Compute translation
    t = centroid_tgt - R @ centroid_src

    return R, t


def yaw_rotation_matrix(yaw_rad):
    """Create a 3D rotation matrix for rotation around the Z axis."""
    c = np.cos(yaw_rad)
    s = np.sin(yaw_rad)
    return np.array([
        [c, -s, 0.0],
        [s,  c, 0.0],
        [0.0, 0.0, 1.0],
    ])


def yaw_from_rotation_matrix(rotation):
    """Extract yaw angle in radians from a 3x3 rotation matrix."""
    return np.arctan2(rotation[1, 0], rotation[0, 0])


def icp(
    source,
    target,
    max_iterations=50,
    tolerance=1e-5,
    max_correspondence_dist=0.15,
    trim_fraction=0.5,
):
    """
    Point-to-point ICP algorithm.

    Args:
        source: (N, 3) source point cloud
        target: (M, 3) target point cloud
        max_iterations: maximum number of ICP iterations
        tolerance: convergence threshold (change in mean error)
        max_correspondence_dist: max distance for valid correspondences
        trim_fraction: fraction of closest correspondences to keep

    Returns:
        T: (4, 4) final transformation matrix
        errors: list of mean errors per iteration
    """
    src = source.copy()
    target_tree = KDTree(target)

    T_total = np.eye(4)
    errors = []

    for i in range(max_iterations):
        src_index, tgt_index, kept_distances = find_correspondences(
            src,
            target_tree,
            max_correspondence_dist,
            trim_fraction=trim_fraction,
        )
        if len(src_index) < 3:
            raise RuntimeError("Not enough correspondences to estimate a rigid transform.")

        source_filtered = src[src_index]
        target_filtered = target[tgt_index]

        R, t = compute_rigid_transform(source_filtered, target_filtered)

        src = (R @ src.T).T + t

        T_step = np.eye(4)
        T_step[:3, :3] = R
        T_step[:3, 3] = t
        T_total = T_step @ T_total

        diff = src[src_index] - target_filtered
        error = np.sqrt(np.mean(np.sum(diff**2, axis=1)))
        errors.append(error)

        if len(errors) > 1 and abs(errors[-1] - errors[-2]) < tolerance:
            break

        fitness = len(kept_distances) / len(source)

    return T_total, errors, fitness


def multistart_yaw_icp(
    source,
    target,
    yaw_min_deg=-20.0,
    yaw_max_deg=20.0,
    yaw_step_deg=2.0,
    **icp_kwargs,
):
    """
    Try a fixed yaw grid and keep the ICP result with the
    smallest final correspondence error.
    """
    yaw_candidates = np.arange(yaw_min_deg, yaw_max_deg + yaw_step_deg, yaw_step_deg)

    best_result = None
    trial_results = []

    for yaw_deg in yaw_candidates:
        yaw_rad = np.deg2rad(yaw_deg)
        init_rotation = yaw_rotation_matrix(yaw_rad)
        rotated_source = (init_rotation @ source.T).T

        try:
            refine_transform, errors, fitness = icp(rotated_source, target, **icp_kwargs)
        except RuntimeError:
            continue

        init_transform = np.eye(4)
        init_transform[:3, :3] = init_rotation
        total_transform = refine_transform @ init_transform

        aligned_source = (total_transform[:3, :3] @ source.T).T + total_transform[:3, 3]
        final_error = errors[-1]
        final_yaw_deg = np.rad2deg(yaw_from_rotation_matrix(total_transform[:3, :3]))
        icp_delta_yaw_deg = final_yaw_deg - yaw_deg

        trial_results.append((yaw_deg, final_error, final_yaw_deg, icp_delta_yaw_deg))

        candidate = {
            "yaw_deg": yaw_deg,
            "transform": total_transform,
            "errors": errors,
            "final_error": final_error,
            "final_yaw_deg": final_yaw_deg,
            "icp_delta_yaw_deg": icp_delta_yaw_deg,
            "aligned_source": aligned_source,
            "trial_results": trial_results,
            "fitness": fitness
        }

        if best_result is None or candidate["final_error"] < best_result["final_error"]:
            best_result = candidate

    if best_result is None:
        raise RuntimeError("All yaw-initialized ICP trials failed.")

    best_result["trial_results"] = trial_results
    return best_result

# Usage:
# T, errors = icp(source_points, target_points)
# aligned_source = (T[:3, :3] @ source_points.T).T + T[:3, 3]
colors = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [0, 1, 1]]  # RGB
clouds = []
show_plots = True

for i in range(1, 6):
    cloud = o3d.io.read_point_cloud(f"snapshot_{i}_processed.ply")
    clouds.append(cloud)

global_transforms = [np.eye(4)]
aligned_clouds = []

for i in range(1, len(clouds)):
# for i in range(4, 5):
    source_points = np.asarray(clouds[i].points)
    target_points = np.asarray(clouds[i - 1].points)

    start = time.perf_counter()
    
    result = multistart_yaw_icp(
        source_points,
        target_points,
        yaw_min_deg=20.0,
        yaw_max_deg=27.0,
        yaw_step_deg=1.0,
        max_iterations=50,
        tolerance=1e-5,
        max_correspondence_dist=0.05,
        trim_fraction=1.0,
    )

    end = time.perf_counter()

    global_transforms.append(global_transforms[-1] @ result["transform"])

    print(f"Pair {i - 1}->{i}")
    print(f"  best initial yaw: {result['yaw_deg']:.2f} deg")
    print(f"  final yaw after ICP: {result['final_yaw_deg']:.2f} deg")
    print(f"  yaw added by ICP: {result['icp_delta_yaw_deg']:.2f} deg")
    print(f"  final error: {result['final_error']:.6f}")
    print(f"  iterations: {len(result['errors'])}")
    print(f"  execution time: {(end-start):.3f}")
    print(f"  fitness: {result['fitness']:.3f}")

    if show_plots:
        errors = result["errors"]
        yaw_values = [trial[0] for trial in result["trial_results"]]
        final_errors = [trial[1] for trial in result["trial_results"]]
        icp_delta_yaws = [trial[3] for trial in result["trial_results"]]

        plt.figure(figsize=(6, 4))
        plt.plot(errors, marker="o")
        plt.xlabel("Iteration")
        plt.ylabel("RMSE")
        plt.title(f"ICP convergence pair {i - 1}->{i}")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(f"icp_rmse_{i}.png", dpi=150)
        plt.show()

        # plt.figure(figsize=(7, 4))
        # plt.plot(yaw_values, final_errors, marker="o")
        # plt.axvline(result["yaw_deg"], color="red", linestyle="--", label="best yaw")
        # plt.xlabel("Initial yaw [deg]")
        # plt.ylabel("Final ICP error")
        # plt.title(f"Yaw grid search pair {i - 1}->{i}")
        # plt.grid(True)
        # plt.legend()
        # plt.tight_layout()
        # plt.show()

        # plt.figure(figsize=(7, 4))
        # plt.plot(yaw_values, icp_delta_yaws, marker="o")
        # plt.axhline(0.0, color="black", linestyle=":")
        # plt.axvline(result["yaw_deg"], color="red", linestyle="--", label="best yaw")
        # plt.xlabel("Initial yaw [deg]")
        # plt.ylabel("Yaw added by ICP [deg]")
        # plt.title(f"ICP rotational refinement pair {i - 1}->{i}")
        # plt.grid(True)
        # plt.legend()
        # plt.tight_layout()
        # plt.show()

combined = o3d.geometry.PointCloud()
for i, (cloud, transform) in enumerate(zip(clouds, global_transforms)):
    aligned_cloud = o3d.geometry.PointCloud(cloud)
    aligned_cloud.transform(transform)
    aligned_cloud.paint_uniform_color(colors[i])
    aligned_clouds.append(aligned_cloud)
    combined += aligned_cloud

#combined.paint_uniform_color([0.65, 0.65, 0.68])
# o3d.io.write_point_cloud("room_map_3d.ply", combined)
figure = o3d.visualization.draw_plotly([combined])
figure.update_traces(marker={"size": 2})
figure.write_html("room_map_3d.html", auto_open=True)