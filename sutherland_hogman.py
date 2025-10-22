# Importing required libraries
import numpy as np
import matplotlib.pyplot as plt


# Defining maximum number of points in polygon
MAX_POINTS = 20

# Function to return x-value of point of intersection of two lines
def x_intersect(x1, y1, x2, y2, x3, y3, x4, y4):
    num = (x1*y2 - y1*x2) * (x3-x4) - (x1-x2) * (x3*y4 - y3*x4)
    den = (x1-x2) * (y3-y4) - (y1-y2) * (x3-x4)
    return num/den

# Function to return y-value of point of intersection of two lines
def y_intersect(x1, y1, x2, y2, x3, y3, x4, y4):
    num = (x1*y2 - y1*x2) * (y3-y4) - (y1-y2) * (x3*y4 - y3*x4)
    den = (x1-x2) * (y3-y4) - (y1-y2) * (x3-x4)
    return num/den

# Function to clip all the edges w.r.t one clip edge of clipping area
def clip(poly_points, poly_size, x1, y1, x2, y2):
    new_points = np.zeros((MAX_POINTS, 2), dtype=int)
    new_poly_size = 0

    # (ix,iy),(kx,ky) are the co-ordinate values of the points
    for i in range(poly_size):
        # i and k form a line in polygon
        k = (i+1) % poly_size
        ix, iy = poly_points[i]
        kx, ky = poly_points[k]

        # Calculating position of first point w.r.t. clipper line
        i_pos = (x2-x1) * (iy-y1) - (y2-y1) * (ix-x1)

        # Calculating position of second point w.r.t. clipper line
        k_pos = (x2-x1) * (ky-y1) - (y2-y1) * (kx-x1)

        # Case 1 : When both points are inside
        if i_pos < 0 and k_pos < 0:
            # Only second point is added
            new_points[new_poly_size] = [kx, ky]
            new_poly_size += 1

        # Case 2: When only first point is outside
        elif i_pos >= 0 and k_pos < 0:
            # Point of intersection with edge and the second point is added
            new_points[new_poly_size] = [x_intersect(x1, y1, x2, y2, ix, iy, kx, ky),
                                         y_intersect(x1, y1, x2, y2, ix, iy, kx, ky)]
            new_poly_size += 1
            new_points[new_poly_size] = [kx, ky]
            new_poly_size += 1

        # Case 3: When only second point is outside
        elif i_pos < 0 and k_pos >= 0:
            # Only point of intersection with edge is added
            new_points[new_poly_size] = [x_intersect(x1, y1, x2, y2, ix, iy, kx, ky),
                                         y_intersect(x1, y1, x2, y2, ix, iy, kx, ky)]
            new_poly_size += 1

        # Case 4: When both points are outside
        else:
            pass  # No points are added, but we add a pass statement to avoid the IndentationError

    # Copying new points into a separate array and changing the no. of vertices
    clipped_poly_points = np.zeros((new_poly_size, 2), dtype=int)
    for i in range(new_poly_size):
        clipped_poly_points[i] = new_points[i]

    return clipped_poly_points, new_poly_size



# Modified function to return clipped points
def suthHodgClip(poly_points, poly_size, clipper_points, clipper_size):
    # i and k are two consecutive indexes
    for i in range(clipper_size):
        k = (i+1) % clipper_size
        poly_points, poly_size = clip(poly_points, poly_size, 
                                    clipper_points[i][0], clipper_points[i][1],
                                    clipper_points[k][0], clipper_points[k][1])
    return poly_points[:poly_size]  # Return only relevant points

# New plotting function
def plot_polygons(subject, clipper, clipped):
    plt.figure(figsize=(8, 6))
    
    # Plot subject polygon (blue)
    subject_poly = plt.Polygon(subject, closed=True, fill=None, 
                             edgecolor='blue', linewidth=2, label='Original Polygon')
    plt.gca().add_patch(subject_poly)
    
    # Plot clipper polygon (green dashed)
    clipper_poly = plt.Polygon(clipper, closed=True, fill=None,
                             edgecolor='green', linestyle='--', linewidth=2, label='Clipping Window')
    plt.gca().add_patch(clipper_poly)
    
    # Plot clipped polygon (red) if any points exist
    if len(clipped) > 0:
        clipped_poly = plt.Polygon(clipped, closed=True, fill=None,
                                 edgecolor='red', linewidth=3, label='Clipped Result')
        plt.gca().add_patch(clipped_poly)
    
    # Configure plot
    plt.title('Polygon Clipping Results')
    plt.axis('equal')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    
    # Set axis limits based on polygons
    all_points = np.vstack([subject, clipper, clipped]) if len(clipped) > 0 else np.vstack([subject, clipper])
    min_x, max_x = np.min(all_points[:, 0])-50, np.max(all_points[:, 0])+50
    min_y, max_y = np.min(all_points[:, 1])-50, np.max(all_points[:, 1])+50
    plt.xlim(min_x, max_x)
    plt.ylim(min_y, max_y)
    
    plt.show()

# Modified driver code
if __name__ == "__main__":
    # Example 1: Square clipper
    # subject = np.array([[2, 5], [5, 7], [5, 1], [2, 2], [4.04, 3.55]]) * 100
    # clipper = np.array([[0.74, 5.17], [2.7, 7.61], [2.86, 0.61], [0.3, 0.65]]) * 100

    # subject = np.array([[2, 5], [5, 7], [5, 1]]) * 100
    # clipper = np.array([[0.74, 5.17], [2.7, 7.61], [2.86, 0.61], [0.3, 0.65]]) * 100
    
    clipper = np.array([[0, 0], [100, 0], [50, 60], [100, 100], [0, 100]]) * 100
    subject = np.array([[25, 25], [75, 25], [75, 75], [25, 75]]) * 100

    # Get clipped points
    clipped = suthHodgClip(subject.copy(), len(subject), 
                          clipper, len(clipper))
    
    # Plot results
    plot_polygons(subject, clipper, clipped)