import numpy as np
from scipy.spatial import Voronoi
import shapely.geometry as shpgeo

def voronoi_finite_polygons_2d(vor, radius=None):
    """
    Reconstruct infinite Voronoi regions in a 2D diagram to finite regions.
    
    Parameters:
    vor : Voronoi
        Input diagram.
    radius : float, optional
        Distance to 'points at infinity'.
    
    Returns:
    regions : list of lists
        Each list contains the vertex indices of a Voronoi region.
    vertices : list of tuples
        Coordinates of the Voronoi vertices.
    """
    if vor.points.shape[1] != 2:
        raise ValueError("Requires 2D input")

    new_regions = []
    new_vertices = vor.vertices.tolist()

    center = vor.points.mean(axis=0)
    if radius is None:
        radius = vor.points.ptp(axis=0).max() * 2

    # Construct a map containing all ridges for a given point
    all_ridges = {}
    for (p1, p2), (v1, v2) in zip(vor.ridge_points, vor.ridge_vertices):
        all_ridges.setdefault(p1, []).append((p2, v1, v2))
        all_ridges.setdefault(p2, []).append((p1, v1, v2))

    # Reconstruct infinite regions
    for p1, region in enumerate(vor.point_region):
        vertices = vor.regions[region]

        if all(v >= 0 for v in vertices):
            # Finite regions
            new_regions.append(vertices)
            continue

        # Reconstruct a non-finite region
        ridges = all_ridges[p1]
        new_region = [v for v in vertices if v >= 0]

        for p2, v1, v2 in ridges:
            if v2 < 0:
                v1, v2 = v2, v1
            if v1 >= 0:
                # Finite ridge between p1 and p2
                continue

            # Compute the missing vertex
            t = vor.points[p2] - vor.points[p1]
            t /= np.linalg.norm(t)
            n = np.array([-t[1], t[0]])

            midpoint = vor.points[[p1, p2]].mean(axis=0)
            direction = np.sign(np.dot(midpoint - center, n)) * n
            far_point = vor.vertices[v2] + direction * radius

            new_vertices.append(far_point.tolist())
            new_region.append(len(new_vertices) - 1)

        # Sort region counterclockwise
        vs = np.asarray([new_vertices[v] for v in new_region])
        c = vs.mean(axis=0)
        angles = np.arctan2(vs[:, 1] - c[1], vs[:, 0] - c[0])
        new_region = np.array(new_region)[np.argsort(angles)]
        new_regions.append(new_region.tolist())

    return new_regions, np.asarray(new_vertices)

def clipped_voronoi(polygon, points):
    """
    Generate a Voronoi diagram for the given points and clip it to the specified polygon.
    
    Parameters:
    polygon : list of tuples
        List of (x, y) coordinates defining the polygon.
    points : numpy.ndarray
        Array of points (shape (n, 2)) for which to generate the Voronoi diagram.
    
    Returns:
    list
        List of Shapely polygons representing the clipped Voronoi regions.
    """
    if not isinstance(points, np.ndarray):
        points = np.array(points)
    
    # Create Shapely polygon
    poly_shapely = shpgeo.Polygon(polygon)
    
    # Compute Voronoi diagram
    vor = Voronoi(points)
    
    # Calculate radius based on polygon bounds and points
    minx, miny, maxx, maxy = poly_shapely.bounds
    # Compute center and radius
    center = np.array([minx + (maxx - minx)/2, miny + (maxy - miny)/2])
    # Distance from center to the farthest vertex of the polygon
    radius_poly = max([np.linalg.norm(np.array(v) - center) for v in poly_shapely.exterior.coords])
    # Distance between the farthest pair of input points
    if len(points) > 1:
        max_dist_points = max(np.linalg.norm(points[i] - points[j])
                              for i in range(len(points)) for j in range(i+1, len(points)))
    else:
        max_dist_points = 0.0
    radius = max(radius_poly, max_dist_points) * 2  # Arbitrary multiplier to ensure coverage
    
    # Generate finite polygons
    regions, vertices = voronoi_finite_polygons_2d(vor, radius=radius)
    
    # Create Shapely polygons for each Voronoi region
    voronoi_polygons = []
    for region in regions:
        polygon_vertices = vertices[region]
        # Close the polygon by repeating the first vertex if necessary
        if len(polygon_vertices) == 0:
            continue
        if not np.array_equal(polygon_vertices[0], polygon_vertices[-1]):
            polygon_vertices = np.vstack([polygon_vertices, polygon_vertices[0]])
        voronoi_poly = shpgeo.Polygon(polygon_vertices)
        voronoi_polygons.append(voronoi_poly)
    
    # Clip each Voronoi polygon with the input polygon
    clipped_regions = []
    for poly in voronoi_polygons:
        try:
            intersection = poly.intersection(poly_shapely)
            if intersection.is_empty:
                continue
            if isinstance(intersection, shpgeo.Polygon):
                clipped_regions.append(intersection)
            elif isinstance(intersection, shpgeo.MultiPolygon):
                clipped_regions.extend(intersection.geoms)
        except Exception as e:
            # Handle exceptions (e.g., Topological errors)
            continue
    
    return clipped_regions




import matplotlib.pyplot as plt
import shapely.geometry as shpgeo
from shapely import ops
from matplotlib.patches import Polygon as mPolygon
from matplotlib.collections import PatchCollection

def plot_voronoi(polygon, points, voronoi_before, voronoi_after):
    fig, ax = plt.subplots(1, 2, figsize=(12, 6))
    
    # Plot original polygon and points
    poly_patch = mPolygon(polygon, fill=False, edgecolor='black')
    for ax_ in ax:
        ax_.add_patch(poly_patch)
        ax_.plot(points[:, 0], points[:, 1], 'ko')
        ax_.set_xlim(min(p[0] for p in polygon)-1, max(p[0] for p in polygon)+1)
        ax_.set_ylim(min(p[1] for p in polygon)-1, max(p[1] for p in polygon)+1)
        ax_.set_aspect('equal')

    # Plot unclipped Voronoi
    if voronoi_before:
        patches = [mPolygon(p.exterior.coords) for p in voronoi_before]
        ax[0].add_collection(PatchCollection(patches, alpha=0.3, edgecolor='blue'))
    ax[0].set_title("Voronoi Before Clipping")

    # Plot clipped Voronoi
    if voronoi_after:
        patches = [mPolygon(p.exterior.coords) for p in voronoi_after]
        ax[1].add_collection(PatchCollection(patches, alpha=0.5, edgecolor='green'))
    ax[1].set_title("Voronoi After Clipping")

    plt.tight_layout()
    plt.show()

def test_clipped_voronoi():
    # Define a non-convex polygon (house shape with indentation)
    polygon = [
        (1, 1),
        (5, 1),
        (5, 5),
        (3, 3),
        (1, 5),
        (1, 1)
    ]
    
    # Define points inside the polygon
    points = np.array([
        [2, 2],
        [4, 2],
        [3, 4],
        [2, 4],
        [4, 4]
    ])
    
    # Create Shapely polygon
    poly_shapely = shpgeo.Polygon(polygon)
    
    # Generate Voronoi diagrams
    vor = Voronoi(points)
    regions, vertices = voronoi_finite_polygons_2d(vor, radius=10)
    voronoi_before = [shpgeo.Polygon(vertices[region]) for region in regions]
    voronoi_after = clipped_voronoi(polygon, points)
    
    # Validate results
    for region in voronoi_after:
        assert region.is_valid
        assert region.within(poly_shapely), "Region not within polygon"
    
    # Plot results
    plot_voronoi(polygon, points, voronoi_before, voronoi_after)

if __name__ == "__main__":
    test_clipped_voronoi()