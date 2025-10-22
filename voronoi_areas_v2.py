import numpy as np
from scipy.spatial import Voronoi
from shapely.geometry import Polygon, Point, LineString, MultiPolygon
from shapely.ops import polygonize, unary_union
import matplotlib.pyplot as plt

def calculate_ridge_extension(p1, p2, polygon):
    """Calculate proper boundary intersections for Voronoi ridges"""
    midpoint = (p1 + p2) / 2
    direction = np.array([p2[1] - p1[1], p1[0] - p2[0]])
    direction /= np.linalg.norm(direction)
    
    intersections = []
    for sign in [1, -1]:
        ray = LineString([midpoint, midpoint + sign * direction * 1000])
        intersection = ray.intersection(polygon.boundary)
        if not intersection.is_empty:
            if intersection.geom_type == 'MultiPoint':
                intersections.extend([np.array(pt.coords)[0] for pt in intersection.geoms])
            else:
                intersections.append(np.array(intersection.coords)[-1])
    
    return intersections if len(intersections) >= 2 else None

def generate_voronoi_regions(points, polygon):
    vor = Voronoi(points)
    all_lines = []
    
    # Process Voronoi ridges
    for (p1_idx, p2_idx), (v1, v2) in zip(vor.ridge_points, vor.ridge_vertices):
        p1, p2 = vor.points[p1_idx], vor.points[p2_idx]
        
        if v1 == -1 or v2 == -1:  # Infinite ridge
            intersections = calculate_ridge_extension(p1, p2, polygon)
            if intersections:
                all_lines.append(LineString(intersections))
        else:  # Finite ridge
            all_lines.append(LineString([vor.vertices[v1], vor.vertices[v2]]))
    
    # Add polygon boundaries
    poly_coords = list(polygon.exterior.coords)
    for i in range(len(poly_coords)-1):
        all_lines.append(LineString([poly_coords[i], poly_coords[i+1]]))
    
    # Generate all polygons
    all_polys = list(polygonize(all_lines))
    
    # Assign polygons to points using precise spatial partitioning
    regions = [[] for _ in points]
    for poly in all_polys:
        if not poly.within(polygon):
            continue
        
        # Find containing point using exact coordinate check
        for i, p in enumerate(points):
            if Point(p).within(poly):
                regions[i].append(poly)
                break
        else:  # Fallback to nearest point using rasterized distance
            centroid = poly.representative_point()
            distances = [centroid.distance(Point(p)) for p in points]
            regions[np.argmin(distances)].append(poly)
    
    # Merge and validate regions
    return [unary_union(r).buffer(0) for r in regions]

def visualize_results(polygon, points, regions):
    fig, ax = plt.subplots(figsize=(15, 10))
    
    # Plot regions with matching edge colors
    colors = plt.cm.tab20.colors
    for i, region in enumerate(regions):
        if region.is_empty:
            continue
        
        if isinstance(region, MultiPolygon):
            for poly in region.geoms:
                x, y = poly.exterior.xy
                ax.fill(x, y, alpha=0.4, fc=colors[i], ec=colors[i], lw=1)
        else:
            x, y = region.exterior.xy
            ax.fill(x, y, alpha=0.4, fc=colors[i], ec=colors[i], lw=1)
    
    # Plot original polygon boundary
    x, y = polygon.exterior.xy
    ax.plot(x, y, 'k-', linewidth=3, zorder=5)
    
    # Plot points
    ax.scatter(points[:, 0], points[:, 1], c='red', s=100, zorder=10)
    
    ax.set_title('Accurate Voronoi Partitioning with Colored Borders', fontsize=14)
    ax.set_aspect('equal')
    plt.show()

# Test case
if __name__ == "__main__":
    polygon_verts = np.array([
        [0, 2], [3, 0], [10, 0], [13, 2],
        [13, 8], [10, 10], [3, 10], [0, 8], [0, 2]
    ])
    points = np.array([[3, 3], [7, 7], [2, 8], [5, 5], [8, 5], [11, 5]])
    polygon = Polygon(polygon_verts)
    
    regions = generate_voronoi_regions(points, polygon)
    visualize_results(polygon, points, regions)