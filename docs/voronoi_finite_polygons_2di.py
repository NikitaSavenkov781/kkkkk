def voronoi_finite_polygons_2d(vor, radius):
    """Reconstruct infinite Voronoi regions in a 2D diagram to finite regions."""
    if vor.points.shape[1] != 2:
        raise ValueError("Requires 2D input") # Check if the input points are 2D

    # Returned values
    new_regions = [] # Initialize a list to store the new finite regions
    new_vertices = vor.vertices.tolist() # Convert Voronoi vertices to a list; this will be extended

    center = vor.points.mean(axis=0) # Calculate the center of the input points; used for clipping

    # The Ridge is the edge between two Voronoi vertices.
    # Construct a map containing all ridges for a given point
    all_ridges = {} # Dictionary to store all ridges (neighboring points and vertex indices) for each point
    for (p1, p2), (v1, v2) in zip(vor.ridge_points, vor.ridge_vertices): # Iterate through ridge points and vertices
        all_ridges.setdefault(p1, []).append((p2, v1, v2)) # Store ridge information for point p1
        all_ridges.setdefault(p2, []).append((p1, v1, v2)) # Store ridge information for point p2

    # Reconstruct infinite regions
    for p1, region in enumerate(vor.point_region): # Iterate through each point and its corresponding region
        vertices = vor.regions[region] # Get the vertex indices for the current region

        if all(v >= 0 for v in vertices): # Check if all vertices in the region are finite (positive indices)
            new_regions.append(vertices) # If all vertices are finite, add the region to the new_regions list
            continue # Move to the next region

        ridges = all_ridges.get(p1, []) # Get the ridges associated with the current point
        new_region = [v for v in vertices if v >= 0] # Initialize a new region with the finite vertices

        for p2, v1, v2 in ridges: # Iterate through the ridges
            if v2 < 0: # Ensure v1 is the finite vertex
                v1, v2 = v2, v1
            if v1 >= 0: # If v1 is finite, continue to the next ridge
                continue

            t = vor.points[p2] - vor.points[p1] # Calculate the vector between the two points forming the ridge
            t /= np.linalg.norm(t) # Normalize the vector

            n = np.array([-t[1], t[0]]) # Calculate the normal vector to the ridge

            midpoint = vor.points[[p1, p2]].mean(axis=0) # Calculate the midpoint of the two points
            direction = np.sign(np.dot(midpoint - center, n)) * n # Determine the direction to extend the ridge
            far_point = midpoint + direction * radius # Calculate the coordinates of the new vertex

            new_vertices.append(far_point.tolist()) # Add the new vertex to the list of vertices
            new_region.append(len(new_vertices) - 1) # Add the index of the new vertex to the new region

        # Ensure at least 3 vertices for a polygon
        # if len(new_region) < 3:
        #     # Handle edge cases by adding more vertices if necessary
        #     # This might involve reflecting points or using a different strategy
        #     # For simplicity, let's just skip these regions for now
        #     continue

        vs = np.asarray([new_vertices[v] for v in new_region]) # Get the coordinates of the vertices in the new region
        c = vs.mean(axis=0) # Calculate the centroid of the vertices
        angles = np.arctan2(vs[:, 1] - c[1], vs[:, 0] - c[0]) # Calculate the angles of each vertex relative to the centroid
        new_region = np.array(new_region)[np.argsort(angles)] # Sort the vertices based on their angles

        new_regions.append(new_region.tolist()) # Add the new region to the list of new regions

    return new_regions, np.asarray(new_vertices) # Return the new regions and vertices