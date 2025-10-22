import numpy as np
from scipy.spatial import Voronoi
from shapely.geometry import Polygon, MultiPolygon, Point, box
import matplotlib.pyplot as plt
from collections import defaultdict

def voronoi_polygons(voronoi, bbox):
    """Generate Shapely polygons for each Voronoi cell, clipped to a bounding box."""
    minx, miny, maxx, maxy = bbox.bounds
    centroid = voronoi.points.mean(axis=0)

    direction_vectors = defaultdict(list)
    for (p, q), rv in zip(voronoi.ridge_points, voronoi.ridge_vertices):
        u, v = sorted(rv)
        if u == -1:
            t = voronoi.points[q] - voronoi.points[p]
            n = np.array([-t[1], t[0]]) / np.linalg.norm(t)
            midpoint = voronoi.points[[p, q]].mean(axis=0)
            direction = np.sign(np.dot(midpoint - centroid, n)) * n
            direction_vectors[p, v].append(direction)
            direction_vectors[q, v].append(direction)

    regions = []
    for i in range(len(voronoi.point_region)):
        region = voronoi.regions[voronoi.point_region[i]]
        if -1 not in region:
            poly = Polygon(voronoi.vertices[region])
            regions.append(poly.intersection(bbox))
            continue

        inf_index = region.index(-1)
        prev_index = (inf_index - 1) % len(region)
        next_index = (inf_index + 1) % len(region)
        j = region[prev_index]
        k = region[next_index]

        if j == k:
            regions.append(Polygon())
            continue

        try:
            dir_j = direction_vectors[i, j][0]
            dir_k = direction_vectors[i, k][0]
        except KeyError:
            regions.append(Polygon())
            continue

        p_j = voronoi.vertices[j]
        p_k = voronoi.vertices[k]
        extension_length = max(maxx - minx, maxy - miny) * 2
        far_j = p_j + extension_length * dir_j
        far_k = p_k + extension_length * dir_k

        poly = Polygon([p_j, p_k, far_k, far_j, p_j])
        clipped_poly = poly.intersection(bbox)
        regions.append(clipped_poly)

    return regions

def clip_voronoi(polygon_coords, points, polygon):
    vor = Voronoi(points)
    bbox = box(*polygon.bounds).buffer(10)
    voronoi_regions = voronoi_polygons(vor, bbox)
    clipped_regions = [region.intersection(polygon) for region in voronoi_regions]
    return clipped_regions

def main():
    # polygon_verts = np.array([[0, 0], [10, 0], [10, 10], [0, 10]])
    # points = np.array([[3, 3], [7, 7], [2, 8], [5, 5]])

    # polygon_verts = np.array([
    #     [5, 0],
    #     [10, 3],
    #     [10, 7],
    #     [5, 10],
    #     [0, 7],
    #     [0, 3]
    # ])
    # points = np.array([[3, 3], [7, 7], [2, 8], [5, 5], [8, 5]])

    # polygon_verts = np.array([
    #     [0, 2],
    #     [3, 0],
    #     [10, 0],
    #     [13, 2],
    #     [13, 8],
    #     [10, 10],
    #     [3, 10],
    #     [0, 8]
    # ])
    # points = np.array([[3, 3], [7, 7], [2, 8], [5, 5], [8, 5], [11, 5]])


    polygon_verts = np.array([
        [0, 0],
        [5, 2],
        [8, 0],
        [10, 3],
        [12, 6],
        [10, 10],
        [5, 8],
        [0, 6]
    ])
    points = np.array([[3, 3], [7, 7], [2, 8], [5, 5], [8, 5], [9, 4]])

    polygon = Polygon(polygon_verts)
    regions = clip_voronoi(polygon_verts, points, polygon)

    fig, ax = plt.subplots(figsize=(10, 10))
    x, y = polygon.exterior.xy
    ax.plot(x, y, 'k-', linewidth=2)
    ax.scatter(points[:, 0], points[:, 1], c='red', zorder=10)
    colors = plt.cm.tab10.colors

    for i, region in enumerate(regions):
        if region.is_empty:
            continue
        if isinstance(region, MultiPolygon):
            for poly in region.geoms:
                if poly.geom_type == 'Polygon':
                    x, y = poly.exterior.xy
                    ax.fill(x, y, alpha=0.4, fc=colors[i % len(colors)])
        elif region.geom_type == 'Polygon':
            x, y = region.exterior.xy
            ax.fill(x, y, alpha=0.4, fc=colors[i % len(colors)])
        elif region.geom_type == 'GeometryCollection':
            for geom in region.geoms:
                if geom.geom_type == 'Polygon':
                    x, y = geom.exterior.xy
                    ax.fill(x, y, alpha=0.4, fc=colors[i % len(colors)])

    ax.set_title('Marching Circles Regions (Voronoi-based)')
    ax.set_aspect('equal')
    plt.show()

if __name__ == "__main__":
    main()