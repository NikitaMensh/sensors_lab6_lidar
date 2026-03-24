from pathlib import Path

import numpy as np
import open3d as o3d
import time
import matplotlib.pyplot as plt


def ensure_normals(cloud, radius=0.2, max_nn=30):
    """Estimate normals if the cloud does not already have them."""
    if not cloud.has_normals():
        cloud.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=max_nn)
        )
    return cloud

def icp_with_history(
    source,
    target,
    max_correspondence_distance=0.5,
    max_iterations=50,
    tolerance=1e-6,
    point_to_plane=False,
):
    transform = np.eye(4)
    rmse_history = []

    if point_to_plane:
        source = ensure_normals(o3d.geometry.PointCloud(source))
        target = ensure_normals(o3d.geometry.PointCloud(target))
        estimation = o3d.pipelines.registration.TransformationEstimationPointToPlane()
    else:
        estimation = o3d.pipelines.registration.TransformationEstimationPointToPoint()

    last_result = None   
    start = time.perf_counter()
    for iteration in range(1, max_iterations + 1):
        result = o3d.pipelines.registration.registration_icp(
            source,
            target,
            max_correspondence_distance=max_correspondence_distance,
            init=transform,
            estimation_method=estimation,
            criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=1),
        )

        transform = result.transformation
        rmse_history.append(float(result.inlier_rmse))
        last_result = result

        if len(rmse_history) > 1 and abs(rmse_history[-1] - rmse_history[-2]) < tolerance:
            end = time.perf_counter()
            return result, iteration, (end - start), rmse_history

    return last_result, iteration, rmse_history


def plot_rmse(history, title, output_png):
    plt.figure(figsize=(6, 4))
    plt.plot(range(1, len(history) + 1), history, marker="o")
    plt.xlabel("Iteration")
    plt.ylabel("RMSE")
    plt.title(title)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_png, dpi=150)
    plt.show()

def icp_with_iteration_count(
    source,
    target,
    max_correspondence_distance=0.05,
    max_iterations=200,
    tolerance=1e-5,
    point_to_plane=False,
):
    transform = np.eye(4)
    prev_rmse = None

    if point_to_plane:
        estimation = o3d.pipelines.registration.TransformationEstimationPointToPlane()
    else:
        estimation = o3d.pipelines.registration.TransformationEstimationPointToPoint()

    start = time.perf_counter()
    for i in range(1, max_iterations + 1):
        result = o3d.pipelines.registration.registration_icp(
            source,
            target,
            max_correspondence_distance=max_correspondence_distance,
            init=transform,
            estimation_method=estimation,
            criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=1),
        )

        transform = result.transformation
        rmse = result.inlier_rmse

        if prev_rmse is not None and abs(prev_rmse - rmse) < tolerance:
            end = time.perf_counter()
            return result, i, (end - start)

        prev_rmse = rmse

    return result, max_iterations, (end - start)

def run_open3d_icp(source, target, max_correspondence_distance=0.5, max_iterations=50):
    """Run Open3D point-to-point and point-to-plane ICP on one pair."""
    source_p2l = ensure_normals(o3d.geometry.PointCloud(source))
    target_p2l = ensure_normals(o3d.geometry.PointCloud(target))

    criteria = o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=max_iterations)

    start_p2p = time.perf_counter()
    result_p2p = o3d.pipelines.registration.registration_icp(
        source,
        target,
        max_correspondence_distance=max_correspondence_distance,
        init=np.eye(4),
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        criteria=criteria,
    )
    end_p2p = time.perf_counter()

    start_p2l = time.perf_counter()
    result_p2l = o3d.pipelines.registration.registration_icp(
        source_p2l,
        target_p2l,
        max_correspondence_distance=max_correspondence_distance,
        init=np.eye(4),
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        criteria=criteria,
    )
    end_p2l = time.perf_counter()

    return result_p2p, result_p2l, (end_p2p - start_p2p), (end_p2l - start_p2l)


def main():
    colors = [[0.65, 0.65, 0.68]]
    clouds = []

    for i in range(1, 6):
        cloud = o3d.io.read_point_cloud(f"snapshot_{i}_processed.ply")
        clouds.append(cloud)

    global_transforms = [np.eye(4)]

    for i in range(1, len(clouds)):
        source = clouds[i]
        target = clouds[i - 1]

        source.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30)
        )
        target.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30)
        )

        result_p2p, iters_p2p, time_p2p, rmse_p2p = icp_with_history(
            source,
            target,
            max_correspondence_distance=0.05,
            max_iterations=200,
            tolerance=1e-5,
            point_to_plane=False,
        )

        print(
            f"Point-to-Point: fitness={result_p2p.fitness:.4f}, "
            f"RMSE={result_p2p.inlier_rmse:.4f}, iterations={iters_p2p}, time={time_p2p:.3f}"
        )

        result_p2l, iters_p2l, time_p2l, rmse_p2l = icp_with_history(
            source,
            target,
            max_correspondence_distance=0.05,
            max_iterations=200,
            tolerance=1e-5,
            point_to_plane=True,
        )

        print(
            f"Point-to-Plane: fitness={result_p2l.fitness:.4f}, "
            f"RMSE={result_p2l.inlier_rmse:.4f}, iterations={iters_p2l}, time={time_p2l:.3f}"
        )

        plot_rmse(rmse_p2p, "Open3D ICP Convergence (Point-to-Point)", f"icp_open3d_p2p_rmse_{i}.png")
        plot_rmse(rmse_p2l, "Open3D ICP Convergence (Point-to-Plane)", f"icp_open3d_p2l_rmse_{i}.png")

        global_transforms.append(global_transforms[-1] @ result_p2l.transformation)

    combined = o3d.geometry.PointCloud()
    aligned_clouds = []

    for cloud, transform in zip(clouds, global_transforms):
        aligned_cloud = o3d.geometry.PointCloud(cloud)
        aligned_cloud.transform(transform)
        # aligned_cloud.paint_uniform_color(colors[i])
        aligned_clouds.append(aligned_cloud)
        combined += aligned_cloud

  #  combined.paint_uniform_color(colors[0])
    o3d.io.write_point_cloud("room_map_3d_open3d.ply", combined)

    figure = o3d.visualization.draw_plotly([combined])
    figure.update_traces(marker={"size": 2})
    figure.write_html("room_map_3d_open3d.html", auto_open=True)

    print("Saved merged map to room_map_3d_open3d.ply")


if __name__ == "__main__":
    main()
