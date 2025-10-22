import numpy as np
import matplotlib.pyplot as plt
from shapely.geometry import Polygon, MultiPolygon
from shapely.ops import unary_union
from tqdm import tqdm

class CellularDecomposition:
    def __init__(self, main_polygon, exclusion_polygons, cell_size):
        """
        Initialize the CellularDecomposition class.
        
        :param main_polygon: A Shapely Polygon object representing the main area.
        :param exclusion_polygons: A list of Shapely Polygon objects to exclude from the main area.
        :param cell_size: The size of each cell (square) in the decomposition.
        """
        self.main_polygon = main_polygon
        self.exclusion_polygons = exclusion_polygons
        self.cell_size = cell_size
        self.decomposed_area = None
        self.node_graph = None

    def decompose(self):
        """
        Decompose the main polygon into a grid of cells, excluding the exclusion polygons.
        """
        # Combine all exclusion polygons into a single polygon
        exclusion_union = unary_union(self.exclusion_polygons)
        
        # Subtract the exclusion union from the main polygon
        self.decomposed_area = self.main_polygon.difference(exclusion_union)
        
        # Create the node graph
        self.node_graph = self._create_node_graph()

    def _create_node_graph(self):
        """
        Create a node graph from the decomposed area.
        
        :return: A dictionary where keys are (x, y) coordinates of the nodes and values are lists of adjacent nodes.
        """
        min_x, min_y, max_x, max_y = self.decomposed_area.bounds
        node_graph = {}

        # Calculate the total number of cells
        total_cells = int((max_x - min_x) / self.cell_size) * int((max_y - min_y) / self.cell_size)
        
        # Use tqdm to show progress
        for x in tqdm(np.arange(min_x, max_x, self.cell_size), total=total_cells, desc="Decomposing"):
            for y in np.arange(min_y, max_y, self.cell_size):
                cell_center = (x + self.cell_size / 2, y + self.cell_size / 2)
                if self.decomposed_area.contains(Polygon([(x, y), (x + self.cell_size, y), 
                                                        (x + self.cell_size, y + self.cell_size), 
                                                        (x, y + self.cell_size)])):
                    node_graph[cell_center] = self._find_adjacent_nodes(cell_center, node_graph)

        return node_graph

    def _find_adjacent_nodes(self, node, node_graph):
        """
        Find adjacent nodes to a given node.
        
        :param node: The (x, y) coordinates of the node.
        :param node_graph: The current node graph.
        :return: A list of adjacent nodes.
        """
        x, y = node
        adjacent_nodes = []
        for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            neighbor = (x + dx * self.cell_size, y + dy * self.cell_size)
            if neighbor in node_graph:
                adjacent_nodes.append(neighbor)
        return adjacent_nodes

    def visualize(self):
        """
        Visualize the node graph.
        """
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

# Example usage
if __name__ == "__main__":
    from shapely.geometry import Polygon

    # Define the main polygon
    main_polygon = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])

    # Define the exclusion polygons
    exclusion_polygons = [
        Polygon([(2, 2), (4, 2), (4, 4), (2, 4)]),
        Polygon([(6, 6), (8, 6), (8, 8), (6, 8)])
    ]

    # Initialize the CellularDecomposition class
    cd = CellularDecomposition(main_polygon, exclusion_polygons, cell_size=0.01)

    # Decompose the area with progress output
    cd.decompose()

    # Visualize the node graph
    cd.visualize()