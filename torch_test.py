import time
from tqdm import tqdm
import pandas as pd

import torch
import numpy as np
from scipy.spatial import Voronoi
import shapely.geometry as sg
from torch.autograd import Function
from torch.optim.lr_scheduler import StepLR

# Include your original Voronoi functions here (voronoi_finite_polygons_2d and clip_voronoi)
import matplotlib.pyplot as plt


import numpy as np
from scipy.spatial import Voronoi
import shapely.geometry as sg

import rclpy 
from rclpy.node import Node

from sensor_msgs.msg import Image
import cv_bridge
import cv2

device = torch.device('cuda')

INFO = 0
WARNING = 1
# INFO = 2


def voronoi_finite_polygons_2d(vor, radius):
    """Reconstruct infinite Voronoi regions in a 2D diagram to finite regions."""

    def log(str, indent_level=0, level=INFO):
        indents = ""
        level_str = ""

        if level == INFO:
            level_str = "[INFO]"
        elif level == WARNING:
            level_str = "[WARNING]"

        for i in range(indent_level):
            indents += "    "
        
        # print(f"* {indents}{level_str} voronoi_finite_polygons_2d: {str}")

    # log(f"Starting voronoi_finite_polygons_2d(vor, radius)")

    if vor.points.shape[1] != 2:
        raise ValueError("Requires 2D input") # Check if the input points are 2D
    
    # log(f"vor obj = {vor}")
    # log(f"radius obj = {radius}")

    # Returned values
    new_regions = [] # Initialize a list to store the new finite regions
    new_vertices = vor.vertices.tolist() # Convert Voronoi vertices to a list; this will be extended
    # log(f"initialized returned values new_regions, new_vertices")

    center = vor.points.mean(axis=0) # Calculate the center of the input points; used for clipping
    # log(f"center = {center}")

    # The Ridge is the edge between two Voronoi vertices.
    # Construct a map containing all ridges for a given point
    all_ridges = {} # Dictionary to store all ridges (neighboring points and vertex indices) for each point
    for (p1, p2), (v1, v2) in zip(vor.ridge_points, vor.ridge_vertices): # Iterate through ridge points and vertices
        all_ridges.setdefault(p1, []).append((p2, v1, v2)) # Store ridge information for point p1
        all_ridges.setdefault(p2, []).append((p1, v1, v2)) # Store ridge information for point p2

    # log(f"created all_ridges map = {all_ridges}")

    # Reconstruct infinite regions
    for p1, region in enumerate(vor.point_region): # Iterate through each point and its corresponding region
        vertices = vor.regions[region] # Get the vertex indices for the current region

        if all(v >= 0 for v in vertices): # Check if all vertices in the region are finite (positive indices)
            new_regions.append(vertices) # If all vertices are finite, add the region to the new_regions list
            continue # Move to the next region

        # log(f"found region with some infinite ridge vertices = {vertices}", indent_level=1)

        ridges = all_ridges.get(p1, []) # Get the ridges associated with the current point
        new_region = [v for v in vertices if v >= 0] # Initialize a new region with the finite vertices
        # log(f"got the ridges, associated with the current points = {ridges}", indent_level=1)

        for p2, v1, v2 in ridges: # Iterate through the ridges
            if v2 < 0: # Ensure v1 is the finite vertex
                # log(f"v1 is a finite vertex. v1 = {v1}, v2 = {v2}", indent_level=2)
                v1, v2 = v2, v1
            if v1 >= 0: # If v1 is finite, continue to the next ridge
                # log(f"v1 is a finite vertex. v1 = {v1}, v2 = {v2}", indent_level=2)
                continue

            # log(f"Starting the finitization of infinite vertex!", indent_level=1, level=WARNING)
            # log(f"vertex is: v1 = {v1}, v2 = {v2}", indent_level=2)
            t = vor.points[p2] - vor.points[p1] # Calculate the vector between the two points forming the ridge
            # log(f"Vector of the ridge = {t}", indent_level=1)
            t /= np.linalg.norm(t) # Normalize the vector
            # log(f"Normalized vector of the ridge = {t}", indent_level=1)

            # log(f"vor.points[p1] = {vor.points[p1]}", indent_level=1)
            # log(f"vor.points[p2] = {vor.points[p2]}", indent_level=1)
            # log(f"t[1] before negation = {t[1]}", indent_level=1)
            n = np.array([-t[1], t[0]]) # Calculate the normal vector to the ridge
            # log(f"t[1] after negation = {t[1]}", indent_level=1)

            midpoint = vor.points[[p1, p2]].mean(axis=0) # Calculate the midpoint of the two points
            direction = np.sign(np.dot(midpoint - center, n)) * n # Determine the direction to extend the ridge
            # log(f"direction = {direction}", indent_level=1)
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



def clip_voronoi(polygon_vertices, points):
    polygon = sg.Polygon(polygon_vertices)
    if not polygon.is_valid:
        polygon = polygon.buffer(0)

    points = np.array(points)
    vor = Voronoi(points)

    minx, miny, maxx, maxy = polygon.bounds
    diagonal = np.hypot(maxx - minx, maxy - miny)
    radius = diagonal * 10
    # radius = diagonal * 1/2

    regions, vertices = voronoi_finite_polygons_2d(vor, radius)

    clipped_regions = []
    for region in regions:
        region_vertices = vertices[region]
        
        # Ensure region is a valid polygon
        if len(region_vertices) < 3:
            continue
        
        voronoi_poly = sg.Polygon(region_vertices)
        if not voronoi_poly.is_valid:
            voronoi_poly = voronoi_poly.buffer(0)
            if voronoi_poly.is_empty:
                continue

        clipped = voronoi_poly.intersection(polygon)
        
        # Handle cases where intersection is not a polygon (e.g., MultiPoint, LineString)
        if clipped.geom_type not in ['Polygon', 'MultiPolygon']:
            continue
        
        if clipped.geom_type == 'MultiPolygon':
            for poly in clipped.geoms:
                clipped_regions.append(poly)
        else:
            clipped_regions.append(clipped)

    return clipped_regions



class VoronoiLoss(Function):
    @staticmethod
    def forward(ctx, points_tensor, polygon_vertices):
        ctx.polygon_vertices = polygon_vertices
        ctx.save_for_backward(points_tensor)
        # Convert to CPU numpy array
        points_np = points_tensor.detach().cpu().numpy()
        clipped_voronoi = clip_voronoi(polygon_vertices, points_np)
        
        if len(clipped_voronoi) == 0:
            return torch.tensor(float('inf'), device=points_tensor.device)
            
        areas = torch.tensor([poly.area for poly in clipped_voronoi], 
                            dtype=torch.float32,
                            device=points_tensor.device)
        
        polygon = sg.Polygon(polygon_vertices)
        poly_area = torch.tensor(polygon.area, dtype=torch.float32)
        areas_sum = torch.sum(areas)
        coeff = poly_area / areas_sum

        # loss = torch.std(areas) / coeff
        loss = torch.std(areas) * coeff
        return loss

    @staticmethod
    def backward(ctx, grad_output):
        points_tensor, = ctx.saved_tensors
        polygon_vertices = ctx.polygon_vertices
        epsilon = 0.01
        
        # Move tensor to CPU for processing
        base_points = points_tensor.detach().cpu().numpy()
        base_loss = VoronoiLoss.apply(points_tensor, polygon_vertices).item()
        
        grad = torch.zeros_like(points_tensor)
        
        for i in range(points_tensor.shape[0]):
            for j in range(2):
                perturbed_points = base_points.copy()
                perturbed_points[i, j] += epsilon
                
                # Create tensor on correct device
                perturbed_tensor = torch.tensor(perturbed_points, 
                                               dtype=torch.float32,
                                               device=points_tensor.device)
                
                with torch.no_grad():
                    perturbed_loss = VoronoiLoss.apply(perturbed_tensor, 
                                                      polygon_vertices).item()
                
                grad[i, j] = (perturbed_loss - base_loss) / epsilon
        
        return grad * grad_output, None







def optimize_voronoi_areas(polygon_vertices, initial_points, num_iterations=100, lr=0.1, lr_step=1.07, debug=False, viz=False):
    node = None
    publisher = None
    bridge = None

    if viz:
        node = Node("voronoi")
        publisher = node.create_publisher(Image, "voronoi_image", 10)
        bridge = cv_bridge.CvBridge()

    points_tensor = torch.tensor(initial_points, 
                                dtype=torch.float32, 
                                device=device,
                                requires_grad=True)
    
    optimizer = torch.optim.Adam([points_tensor], lr=lr)
    
    # Define a StepLR scheduler
    scheduler = StepLR(optimizer, step_size=1, gamma=0.5)
    
    loss_history = []
    
    first_loss_done = False
    lr_thresh = lr

    best_points = None 
    best_loss = None


    for epoch in range(num_iterations):
        optimizer.zero_grad()
        loss = VoronoiLoss.apply(points_tensor, polygon_vertices)
        loss.backward()
        # print(f"@!@!@!@!@! 1.: {points_tensor}")
        optimizer.step()
        # print(f"@!@!@!@!@! 2.: {points_tensor}")
        
        # Project points back into polygon if needed
        with torch.no_grad():
            polygon = sg.Polygon(polygon_vertices)
            points_np = points_tensor.detach().cpu().numpy()

            if viz:
                img = render_clipped_voronoi(points_np, polygon_vertices)
                img_msg = bridge.cv2_to_imgmsg(img)
                publisher.publish(img_msg)

            for i in range(len(points_np)):
                point = sg.Point(points_np[i])
                if not polygon.contains(point):
                    nearest = polygon.exterior.interpolate(polygon.exterior.project(point))
                    points_tensor[i] = torch.tensor([nearest.x, nearest.y], 
                                                device=device)
        if debug:
            print(f"current loss: {loss.item()}")
        if loss.item() < 0:
            if debug:
                print("NEGATIVE LOSSSSSS")
            return points_tensor.detach().cpu().numpy(), loss_history, loss.item()
        else:
            loss_history.append(loss.item())

            # Save best steps
            if best_loss is None or best_loss > loss.item():
                best_loss = loss.item()
                best_points = points_tensor.detach().cpu().numpy()

            # Update learning rate
            if debug:
                pass
                # print(f"lr_thresh: {lr_thresh}")
            # if not first_loss_done:
            #     first_loss_done = True
            #     lr_thresh = loss / 9
            # else: 
            print(f"lr_thresh: {lr_thresh}")
            if loss < lr_thresh:
                scheduler.step()
                lr_thresh /= (lr_step * 1.2)
                if debug:
                    print(f"loss: {loss}, lr/8: {lr/8}")
                if loss < lr / 8:
                    break
            if debug:
                pass
                # print(f'Epoch {epoch+1}/{num_iterations}, Loss: {loss.item():.4f}, LR: {optimizer.param_groups[0]["lr"]}')
                # print(f'best_loss: {best_loss}')
    
    return best_points, loss_history, best_loss



def render_clipped_voronoi(points_, poly_):
    clipped_voronoi = clip_voronoi(poly_, points_)
    fig, ax = plt.subplots()
    polygon = sg.Polygon(poly_)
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

    ax.plot(points_[:, 0], points_[:, 1], 'ko')
    fig.canvas.draw()
    img_plot = np.array(fig.canvas.renderer.buffer_rgba())
    
    plt.close('all')
    return img_plot



def plot_clipped_voronoi(points_, poly_):
    clipped_voronoi = clip_voronoi(poly_, points_)
    fig, ax = plt.subplots()
    polygon = sg.Polygon(poly_)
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

    ax.plot(points_[:, 0], points_[:, 1], 'ko')
    plt.show()
    plt.close('all')




def biggest_power_of_ten(x):
    x_ = x
    i = 0

    while (x_ / 10 >= 1):
        i += 1
        x_ = x_ / 10

    return i




def optimize_points_for_n_times_or_reach_loss(epoch_number, iter_number, polygon_vert, point_num, debug=False, viz=False):
    min_ = np.min(polygon_vertices)
    max_ = np.max(polygon_vertices)

    lr_coeff = max_ - min_ # alpha
    # satisfactory_loss = lr_coeff / 20
    satisfactory_loss = sg.Polygon(polygon_vertices).area * 0.05 #/ point_num
    
    epoch_number_ = epoch_number
    initial_points = np.random.rand(point_num, 2) * 10 ** biggest_power_of_ten(lr_coeff)

    best_points = None
    best_loss = None
    loss_history = None

    while epoch_number_ > 0:
        initial_points = np.random.rand(point_num, 2) * 10 ** biggest_power_of_ten(lr_coeff)
        try:
            optimized_points, loss_history, last_loss = optimize_voronoi_areas(
                polygon_vert,
                initial_points,
                num_iterations=iter_number,
                lr=0.08 * lr_coeff,
                debug=debug,
                viz=viz
            )

            if best_loss is None or best_loss > last_loss:
                best_loss = last_loss
                best_points = optimized_points
                if debug:
                    print(f"best_loss: {best_loss}, satisfactory_loss: {satisfactory_loss}")
                if best_loss <= satisfactory_loss:
                    return best_points, best_loss, loss_history

            epoch_number_ -= 1
        except ValueError as e:
            if debug:
                print("AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAa")

    return best_points, best_loss, loss_history


# Example usage
if __name__ == "__main__":
    rclpy.init()

    polygons = []
    polygon_names = []

    polygon_vertices = np.array([
        [0, 0],
        [5, 2],
        [8, 0],
        [10, 3],
        [12, 6],
        [10, 10],
        [5, 8],
        [0, 6]
    ])


    polygons.append(polygon_vertices)
    polygon_names.append("concave_simple")

    polygon_vertices = np.array([
        [0, 2],
        [3, 0],
        [10, 0],
        [13, 2],
        [13, 8],
        [10, 10],
        [3, 10],
        [0, 8]
    ])

    polygons.append(polygon_vertices)
    polygon_names.append("convex")


    points = [
        (12.540, 3.930), (12.380, 4.830), (11.220, 5.210), (10.540, 6.190), (9.780, 6.290),
        (8.780, 5.770), (8.160, 6.790), (8.860, 7.790), (8.180, 8.770), (7.240, 8.930),
        (6.440, 8.490), (6.240, 7.490), (6.340, 6.550), (5.160, 5.970), (.480, 5.030),
        (6.080, 4.130), (7.060, 4.430), (7.780, 3.610), (6.860, 2.710), (6.460, 2.070),
        (6.160, 0.950), (6.460, 0.350), (7.760, 0.270), (8.160, 0.070), (8.720, 0.390),
        (9.320, 0.750), (8.840, 2.390), (8.740, 3.050), (9.180, 3.430), (9.820, 3.090),
        (10.380, 1.930), (11.280, 0.890), (12.240, 0.850), (13.440, 1.630), (13.340, 2.750)
    ]

        # (12,540; 3,930)
        # (12,380; 4,830)
        # (11,220; 5,210)
        # (10,540; 6,190)
        # (9,780; 6,290)
        # (8,780; 5,770)
        # (8,160; 6,790)
        # (8,860; 7,790)
        # (8,180; 8,770)
        # (7,240; 8,930)
        # (6,440; 8,490)
        # (6,240; 7,490)
        # (6,340; 6,550)
        # (5,160; 5,970)
        # (,480; 5,030)
        # (6,080; 4,130)
        # (7,060; 4,430)
        # (7,780; 3,610)
        # (6,860; 2,710)
        # (6,460; 2,070)
        # (6,160; 0,950)
        # (6,460; 0,350)
        # (7,760; 0,270)
        # (8,160; 0,070)
        # (8,720; 0,390)
        # (9,320; 0,750)
        # (8,840; 2,390)
        # (8,740; 3,050)
        # (9,180; 3,430)
        # (9,820; 3,090)
        # (10,380; 1,930)
        # (11,280; 0,890)
        # (12,240; 0,850)
        # (13,440; 1,630)
        # (13,340; 2,750)

    # Converting the points to a NumPy array
    polygon_vertices = np.array(points)
    polygons.append(polygon_vertices)
    polygon_names.append("concave_complex")


    # polygon_vertices = np.array([
    #     [0, 0],
    #     [10, 0],
    #     [10, 10],
    #     [5, 5],
    #     [0, 10]
    # ])

    # polygons.append(polygon_vertices)
    # polygon_names.append("concave_simple_2")

    # polygon_vertices = np.array([
    #     [0, 0],
    #     [10, 0],
    #     [10, 10],
    #     # [5, 5],
    #     [0, 10]
    # ])

    # polygons.append(polygon_vertices)
    polygon_names.append("concave_simple_2")

    optimized_points, loss, loss_history = None, None, None

    optimized_points, loss, loss_history = optimize_points_for_n_times_or_reach_loss(5, 300, polygon_vertices, 7, debug=True, viz=True)

    rclpy.shutdown()
