import numpy as np
from scipy.spatial import Voronoi
from shapely.geometry import Polygon, MultiPoint

def voronoi_finite_polygons_2d(vor, radius=None):
    """Adapted from spatial-computation/voronoi.py [4]"""
    if vor.points.shape[1] != 2:
        raise ValueError("Requires 2D input")

    new_regions = []
    new_vertices = vor.vertices.tolist()

    center = vor.points.mean(axis=0)
    if radius is None:
        radius = vor.points.ptp().max() * 2

    # Reconstruct infinite regions
    all_ridges = {}
    for (p1, p2), (v1, v2) in zip(vor.ridge_points, vor.ridge_vertices):
        all_ridges.setdefault(p1, []).append((p2, v1, v2))
        all_ridges.setdefault(p2, []).append((p1, v1, v2))

    for p1, region in enumerate(vor.regions):
        if not region or -1 not in region:
            new_regions.append(region)
            continue

        ridges = all_ridges.get(p1, [])
        new_region = [v for v in region if v != -1]

        for p2, v1, v2 in ridges:
            if v2 < 0:
                v1, v2 = v2, v1
            if v1 >= 0:
                continue

            # Compute direction vector
            t = vor.points[p2] - vor.points[p1]
            t /= np.linalg.norm(t)
            n = np.array([-t[1], t[0]])

            # Create new vertex at sufficient distance
            midpoint = vor.points[[p1, p2]].mean(axis=0)
            direction = np.sign(np.dot(midpoint - center, n)) * n
            far_point = vor.vertices[v2] + direction * radius

            new_region.append(len(new_vertices))
            new_vertices.append(far_point.tolist())

        # Sort vertices clockwise
        vs = np.asarray([new_vertices[v] for v in new_region])
        c = vs.mean(axis=0)
        angles = np.arctan2(vs[:,1] - c[1], vs[:,0] - c[0])
        new_region = np.array(new_region)[np.argsort(angles)]

        new_regions.append(new_region.tolist())

    return new_regions, np.asarray(new_vertices)

def clip_voronoi_to_polygon(input_polygon, points):
    """
    Generate Voronoi diagram for points and clip to input polygon
    
    Args:
        input_polygon (shapely.Polygon): Polygon to clip Voronoi diagram
        points (np.array): Nx2 array of seed points
        
    Returns:
        list: Shapely Polygons representing clipped Voronoi cells
    """
    vor = Voronoi(points)
    regions, vertices = voronoi_finite_polygons_2d(vor)
    
    clipped_polygons = []
    for region in regions:
        if not region or len(region) < 3:  # Skip regions with fewer than 3 vertices
            continue
            
        # Create Voronoi polygon from vertices
        poly_vertices = vertices[region]
        
        # Ensure the polygon is valid (at least 3 vertices)
        if len(poly_vertices) < 3:
            continue
        
        voronoi_poly = Polygon(poly_vertices)
        
        # Clip with input polygon and fix geometry
        clipped = voronoi_poly.intersection(input_polygon).buffer(0)
        if not clipped.is_empty:
            if clipped.geom_type == 'MultiPolygon':
                clipped_polygons.extend(list(clipped.geoms))
            else:
                clipped_polygons.append(clipped)
    
    return clipped_polygons

# Define input polygon and points
from shapely.geometry import Polygon
import matplotlib.pyplot as plt

input_poly = Polygon([(0,0), (5,0), (2.5,5), (0,0)])  # Non-convex polygon
points = np.random.rand(10, 2) * np.array([5, 5])  # Generate random points

# Generate clipped Voronoi diagram
cells = clip_voronoi_to_polygon(input_poly, points)

# Plot results
fig, ax = plt.subplots()
for cell in cells:
    x,y = cell.exterior.xy
    ax.plot(x, y)
ax.plot(points[:,0], points[:,1], 'ko')
ax.set_aspect('equal')
plt.show()
