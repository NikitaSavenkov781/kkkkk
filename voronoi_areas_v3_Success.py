import numpy as np
from scipy.spatial import Voronoi
import shapely.geometry as sg

def voronoi_finite_polygons_2d(vor, radius):
    """Reconstruct infinite Voronoi regions in a 2D diagram to finite regions."""
    if vor.points.shape[1] != 2:
        raise ValueError("Requires 2D input")

    new_regions = []
    new_vertices = vor.vertices.tolist()

    center = vor.points.mean(axis=0)

    # Construct a map containing all ridges for a given point
    all_ridges = {}
    for (p1, p2), (v1, v2) in zip(vor.ridge_points, vor.ridge_vertices):
        all_ridges.setdefault(p1, []).append((p2, v1, v2))
        all_ridges.setdefault(p2, []).append((p1, v1, v2))

    # Reconstruct infinite regions
    for p1, region in enumerate(vor.point_region):
        vertices = vor.regions[region]

        if all(v >= 0 for v in vertices):
            new_regions.append(vertices)
            continue

        ridges = all_ridges.get(p1, [])
        new_region = [v for v in vertices if v >= 0]

        for p2, v1, v2 in ridges:
            if v2 < 0:
                v1, v2 = v2, v1
            if v1 >= 0:
                continue

            t = vor.points[p2] - vor.points[p1]
            t /= np.linalg.norm(t)
            n = np.array([-t[1], t[0]])

            midpoint = vor.points[[p1, p2]].mean(axis=0)
            direction = np.sign(np.dot(midpoint - center, n)) * n
            far_point = midpoint + direction * radius

            new_vertices.append(far_point.tolist())
            new_region.append(len(new_vertices) - 1)

        vs = np.asarray([new_vertices[v] for v in new_region])
        c = vs.mean(axis=0)
        angles = np.arctan2(vs[:, 1] - c[1], vs[:, 0] - c[0])
        new_region = np.array(new_region)[np.argsort(angles)]

        new_regions.append(new_region.tolist())

    return new_regions, np.asarray(new_vertices)

def clip_voronoi(polygon_vertices, points):
    polygon = sg.Polygon(polygon_vertices)
    if not polygon.is_valid:
        polygon = polygon.buffer(0)

    points = np.array(points)
    vor = Voronoi(points)

    minx, miny, maxx, maxy = polygon.bounds
    diagonal = np.hypot(maxx - minx, maxy - miny)
    radius = diagonal * 2

    regions, vertices = voronoi_finite_polygons_2d(vor, radius)

    clipped_regions = []
    for region in regions:
        region_vertices = vertices[region]
        voronoi_poly = sg.Polygon(region_vertices)
        if not voronoi_poly.is_valid:
            voronoi_poly = voronoi_poly.buffer(0)
            if voronoi_poly.is_empty:
                continue

        intersection = voronoi_poly.intersection(polygon)
        if intersection.is_empty:
            continue

        if intersection.geom_type == 'MultiPolygon':
            clipped_regions.extend(intersection.geoms)
        else:
            clipped_regions.append(intersection)

    return clipped_regions

# Example usage:
if __name__ == "__main__":
    polygon_vertices = [[0, 2], [3, 0], [10, 0], [13, 2], [13, 8], [10, 10], [3, 10], [0, 8], [0, 2]]
    points = np.array([[3, 3], [7, 7], [2, 8], [5, 5], [8, 5]])
    # points = np.array([[3, 3], [7, 7], [2, 8], [5, 5], [8, 5], [9, 4]])
    clipped_voronoi = clip_voronoi(polygon_vertices, points)
    print(f"clipped_voronoi: {clipped_voronoi}")
    print(f"clipped_voronoi[0].area: {clipped_voronoi[0].area}")
    

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()

    polygon = sg.Polygon(polygon_vertices)
    x, y = polygon.exterior.xy
    ax.plot(x, y, 'k-')

    for region in clipped_voronoi:
        if region.geom_type == 'Polygon':
            x, y = region.exterior.xy
            ax.fill(x, y, alpha=0.4)
        elif region.geom_type == 'MultiPolygon':
            for part in region.geoms:
                x, y = part.exterior.xy
                ax.fill(x, y, alpha=0.4)

    ax.plot(points[:, 0], points[:, 1], 'ko')
    plt.show()