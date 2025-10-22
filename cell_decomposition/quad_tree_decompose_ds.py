import numpy as np
from shapely.geometry import Polygon, Point
from shapely.ops import unary_union
from shapely.prepared import prep
from tqdm import tqdm

class QuadTree:
    def __init__(self, boundary, depth_factor, current_depth=0):
        self.boundary = boundary
        self.depth_factor = depth_factor
        self.current_depth = current_depth
        self.children = None
        self.is_valid = None
        self.grid_position = None
        self.cell_size = None

    def subdivide(self):
        if self.children is not None:
            return

        x_min, y_min, x_max, y_max = self.boundary.bounds
        size = (x_max - x_min)/2
        self.cell_size = size
        
        # Calculate all child boundaries at once
        self.children = [
            QuadTree(Polygon([
                (x_min, y_min),
                (x_min + size, y_min),
                (x_min + size, y_min + size),
                (x_min, y_min + size)
            ]), self.depth_factor, self.current_depth + 1),
            QuadTree(Polygon([
                (x_min + size, y_min),
                (x_max, y_min),
                (x_max, y_min + size),
                (x_min + size, y_min + size)
            ]), self.depth_factor, self.current_depth + 1),
            QuadTree(Polygon([
                (x_min, y_min + size),
                (x_min + size, y_min + size),
                (x_min + size, y_max),
                (x_min, y_max)
            ]), self.depth_factor, self.current_depth + 1),
            QuadTree(Polygon([
                (x_min + size, y_min + size),
                (x_max, y_min + size),
                (x_max, y_max),
                (x_min + size, y_max)
            ]), self.depth_factor, self.current_depth + 1)
        ]

    def validate_and_subdivide(self, main_prep, exclusion_prep):
        if self.is_valid is not None:
            return self.is_valid

        # Fast boundary checks
        in_main = main_prep.intersects(self.boundary)
        in_exclusion = exclusion_prep.intersects(self.boundary)
        
        if not in_main:
            self.is_valid = False
            return False
            
        if self.current_depth < self.depth_factor:
            self.subdivide()
            for child in self.children:
                child.validate_and_subdivide(main_prep, exclusion_prep)
            self.is_valid = any(child.is_valid for child in self.children)
        else:
            # Final depth validation
            center = self.boundary.centroid
            self.is_valid = bool(main_prep.contains(center) and not exclusion_prep.contains(center))
            
        return self.is_valid

class CellularDecomposition:
    def __init__(self, main_polygon, exclusion_polygons, cell_size):
        self.main_polygon = main_polygon
        self.exclusion_polygons = exclusion_polygons
        self.cell_size = cell_size
        self.node_graph = {}
        
        # Calculate depth factor based on initial bounds
        x_min, y_min, x_max, y_max = main_polygon.bounds
        initial_size = max(x_max - x_min, y_max - y_min)
        self.depth_factor = int(np.ceil(np.log2(initial_size / cell_size)))
        
        # Prepare geometries
        self.main_prep = prep(main_polygon)
        self.exclusion_prep = prep(unary_union(exclusion_polygons))

    def decompose(self):
        initial_bound = self.main_polygon.envelope
        self.root = QuadTree(initial_bound, self.depth_factor)
        self.root.validate_and_subdivide(self.main_prep, self.exclusion_prep)
        self._collect_leaf_nodes(self.root)
        self._connect_neighbors()

    def _collect_leaf_nodes(self, node):
        if node.children:
            for child in node.children:
                self._collect_leaf_nodes(child)
        elif node.is_valid:
            x, y = node.boundary.centroid.x, node.boundary.centroid.y
            self.node_graph[(x, y)] = []

    def _connect_neighbors(self):
        nodes = list(self.node_graph.keys())
        size = self.cell_size
        tolerance = size * 0.1  # Account for floating point errors
        
        for (x, y) in nodes:
            # Check all 4 possible neighbors
            neighbors = [
                (x + size, y),
                (x - size, y),
                (x, y + size),
                (x, y - size)
            ]
            
            for nx, ny in neighbors:
                if (nx, ny) in self.node_graph:
                    self.node_graph[(x, y)].append((nx, ny))

    def get_node_graph(self):
        return self.node_graph

# Visualization function remains the same
import matplotlib.pyplot as plt

def visualize_node_graph(node_graph, main_polygon, exclusion_polygons):
    # Plot the main polygon
    x, y = main_polygon.exterior.xy
    plt.fill(x, y, alpha=0.5, label='Main Polygon')
    # Plot the exclusion polygons
    for exclusion in exclusion_polygons:
        x, y = exclusion.exterior.xy
        plt.fill(x, y, color='red', alpha=0.3, label='Exclusion Polygon')
    # Plot the nodes and their connections
    for node, neighbors in node_graph.items():
        plt.scatter(node[0], node[1], color='blue', zorder=5)
        for neighbor in neighbors:
            plt.plot([node[0], neighbor[0]], [node[1], neighbor[1]], color='green', linewidth=0.5)
    # Set plot limits and labels
    plt.xlim(main_polygon.bounds[0] - 1, main_polygon.bounds[2] + 1)
    plt.ylim(main_polygon.bounds[1] - 1, main_polygon.bounds[3] + 1)
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.title('Node Graph Visualization')
    plt.legend()
    plt.show()

# Example Usage
if __name__ == "__main__":
    main_polygon = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])
    exclusion_polygons = [Polygon([(2, 2), (8, 2), (8, 8), (2, 8)])]
    cell_size = 0.1
    
    cd = CellularDecomposition(main_polygon, exclusion_polygons, cell_size)
    cd.decompose()
    node_graph = cd.get_node_graph()
    visualize_node_graph(node_graph, main_polygon, exclusion_polygons)