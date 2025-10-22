import numpy as np
import matplotlib.pyplot as plt
from shapely.geometry import Polygon, MultiPolygon
from shapely.ops import unary_union

class CellularDecomposition:
    def __init__(self, main_polygon, exclusion_polygons, cell_size):
        self.main_polygon = main_polygon
        self.exclusion_polygons = exclusion_polygons
        self.cell_size = cell_size
        self.decomposed_area = None
        self.node_graph = None

    def decompose(self):
        # Combine all exclusion polygons into a single polygon
        exclusion_union = unary_union(self.exclusion_polygons)
        
        # Subtract the exclusion union from the main polygon
        self.decomposed_area = self.main_polygon.difference(exclusion_union)
        
        # Create the node graph
        self.node_graph = self._create_node_graph()

    def _create_node_graph(self):
        min_x, min_y, max_x, max_y = self.decomposed_area.bounds
        node_graph = {}

        for x in np.arange(min_x, max_x, self.cell_size):
            for y in np.arange(min_y, max_y, self.cell_size):
                cell_center = (x + self.cell_size / 2, y + self.cell_size / 2)
                if self.decomposed_area.contains(Polygon([(x, y), (x + self.cell_size, y),
                                                           (x + self.cell_size, y + self.cell_size),
                                                           (x, y + self.cell_size)])):
                    node_graph[cell_center] = self._find_adjacent_nodes(cell_center, node_graph)
        
        return node_graph

    def _find_adjacent_nodes(self, node, node_graph):
        x, y = node
        adjacent_nodes = []
        for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            neighbor = (x + dx * self.cell_size, y + dy * self.cell_size)
            if neighbor in node_graph:
                adjacent_nodes.append(neighbor)
        return adjacent_nodes

    def visualize(self):
        fig, ax = plt.subplots()
        
        # Plot the main polygon
        ax.add_patch(plt.Polygon(self.main_polygon.exterior.coords, fill=False, color='blue', linewidth=2))
        
        # Plot the exclusion polygons
        for poly in self.exclusion_polygons:
            ax.add_patch(plt.Polygon(poly.exterior.coords, fill=False, color='red', linewidth=2))
        
        # Plot the decomposed area
        ax.add_patch(plt.Polygon(self.decomposed_area.exterior.coords, fill=False, color='green', linewidth=2))
        
        # Plot the nodes and edges
        for node, neighbors in self.node_graph.items():
            x, y = node
            ax.plot(x, y, 'bo')  # Node
            for neighbor in neighbors:
                nx, ny = neighbor
                ax.plot([x, nx], [y, ny], 'k-')  # Edge
        
        # Set plot limits and labels
        ax.set_xlim(self.main_polygon.bounds[0] - 1, self.main_polygon.bounds[2] + 1)
        ax.set_ylim(self.main_polygon.bounds[1] - 1, self.main_polygon.bounds[3] + 1)
        ax.set_aspect('equal')
        ax.set_title('Cellular Decomposition Node Graph')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')

        plt.show()

# Define the main polygon with a concave shape
main_polygon = Polygon([(0, 0), (10, 0), (10, 10), (5, 5), (0, 10)])

# Define the exclusion polygons with complex shapes
exclusion_polygons = [
    Polygon([(2, 2), (4, 2), (3, 4)]),
    Polygon([(6, 6), (8, 6), (7, 8)]),
    Polygon([(1, 8), (3, 8), (2, 6)]),
    Polygon([(7, 2), (9, 2), (8, 4)])
]

# Initialize the CellularDecomposition class
cd = CellularDecomposition(main_polygon, exclusion_polygons, cell_size=0.1)

# Decompose the area
cd.decompose()

# Visualize the node graph
cd.visualize()