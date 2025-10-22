import numpy as np
from scipy.spatial import Voronoi, voronoi_plot_2d
import matplotlib.pyplot as plt
from shapely.geometry import Polygon, Point, GeometryCollection
from shapely.ops import unary_union

def voronoi_finite_polygons_2d(vor, radius=None):
    """
    Reconstruct infinite Voronoi regions in a 2D diagram to finite regions.
    """
    if radius is None:
        radius = 2 * max(max(abs(i)) for i in vor.points)

    new_regions = []
    new_vertices = vor.vertices.tolist()

    center = vor.points.mean(axis=0)
    for pointidx, simplex in zip(vor.ridge_points, vor.ridge_vertices):
        simplex = np.asarray(simplex)
        if np.any(simplex < 0):
            i = simplex[simplex >= 0][0]  # finite end Voronoi vertex

            t = vor.points[pointidx[1]] - vor.points[pointidx[0]]  # tangent
            t /= np.linalg.norm(t)
            n = np.array([-t[1], t[0]])  # normal

            midpoint = vor.points[pointidx].mean(axis=0)
            direction = np.sign(np.dot(midpoint - center, n)) * n
            far_point = vor.vertices[i] + direction * radius

            new_vertices.append(far_point.tolist())
            simplex[simplex < 0] = len(new_vertices) - 1
            new_regions.append(simplex.tolist())

    return new_regions, np.asarray(new_vertices)

def clip_voronoi(points, polygon):
    vor = Voronoi(points)
    regions, vertices = voronoi_finite_polygons_2d(vor)

    polygons = []
    for region in regions:
        polygon_vertices = vertices[region]
        if len(polygon_vertices) >= 4:  # Ensure at least 4 vertices
            polygons.append(Polygon(polygon_vertices))

    clipped_polygons = unary_union([polygon.intersection(poly) for poly in polygons])

    return clipped_polygons

# Example usage
points = np.random.rand(10, 2)  # Random points
polygon = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])  # Example polygon

clipped_voronoi = clip_voronoi(points, polygon)

# Plotting the result
fig, ax = plt.subplots()
ax.plot(*polygon.exterior.xy, '--', label='Polygon')

# Check if the result is a GeometryCollection
if isinstance(clipped_voronoi, GeometryCollection):
    for geom in clipped_voronoi.geoms:
        if geom.geom_type == 'Polygon':
            ax.plot(*geom.exterior.xy, label='Clipped Voronoi')
else:
    ax.plot(*clipped_voronoi.exterior.xy, label='Clipped Voronoi')

ax.legend()
plt.show()
