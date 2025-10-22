import numpy as np
from shapely.geometry import Polygon, Point
from shapely.ops import unary_union
from shapely.affinity import translate

class QuadTree:
    def __init__(self, boundary, max_points=4):
        self.boundary = boundary
        self.max_points = max_points
        self.points = []
        self.divided = False
        self.nw = None
        self.ne = None
        self.sw = None
        self.se = None

    def insert(self, point):
        if not self.boundary.contains(point):
            return False
        if len(self.points) < self.max_points:
            self.points.append(point)
            return True
        if not self.divided:
            self.divide()
        return (self.nw.insert(point) or
                self.ne.insert(point) or
                self.sw.insert(point) or
                self.se.insert(point))

    def divide(self):
        x_min, y_min, x_max, y_max = self.boundary.bounds
        x_mid = (x_min + x_max) / 2
        y_mid = (y_min + y_max) / 2

        self.nw = QuadTree(Polygon([(x_min, y_min), (x_mid, y_min), (x_mid, y_mid), (x_min, y_mid)]), self.max_points)
        self.ne = QuadTree(Polygon([(x_mid, y_min), (x_max, y_min), (x_max, y_mid), (x_mid, y_mid)]), self.max_points)
        self.sw = QuadTree(Polygon([(x_min, y_mid), (x_mid, y_mid), (x_mid, y_max), (x_min, y_max)]), self.max_points)
        self.se = QuadTree(Polygon([(x_mid, y_mid), (x_max, y_mid), (x_max, y_max), (x_mid, y_max)]), self.max_points)

        self.divided = True

    def query_range(self, range_polygon):
        found = []
        if not self.boundary.intersects(range_polygon):
            return found
        for point in self.points:
            if range_polygon.contains(point):
                found.append(point)
        if self.divided:
            found.extend(self.nw.query_range(range_polygon))
            found.extend(self.ne.query_range(range_polygon))
            found.extend(self.sw.query_range(range_polygon))
            found.extend(self.se.query_range(range_polygon))
        return found


import numpy as np
from shapely.geometry import Polygon, Point
from shapely.ops import unary_union
from tqdm import tqdm

class CellularDecomposition:
    def __init__(self, main_polygon, exclusion_polygons, cell_size):
        self.main_polygon = main_polygon
        self.exclusion_polygons = exclusion_polygons
        self.cell_size = cell_size
        self.node_graph = {}

    def decompose(self):
        # Generate a grid of points within the main polygon
        x_min, y_min, x_max, y_max = self.main_polygon.bounds
        points = []
        for x in np.arange(x_min, x_max, self.cell_size):
            for y in np.arange(y_min, y_max, self.cell_size):
                point = Point(x, y)
                if self.main_polygon.contains(point) and not any(exclusion.contains(point) for exclusion in self.exclusion_polygons):
                    points.append(point)

        # Create the node graph
        for point in tqdm(points, desc="Decomposing", unit="point"):
            self.node_graph[(point.x, point.y)] = self._get_neighbors(point, points)

    def _get_neighbors(self, point, points):
        neighbors = []
        for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            neighbor_point = Point(point.x + dx * self.cell_size, point.y + dy * self.cell_size)
            if (neighbor_point.x, neighbor_point.y) in self.node_graph:
                neighbors.append((neighbor_point.x, neighbor_point.y))
        return neighbors

    def get_node_graph(self):
        return self.node_graph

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


if __name__ == "__main__":
    main_polygon = Polygon([(0, 0), (1000, 0), (1000, 1000), (0, 1000)])
    # exclusion_polygons = []
    exclusion_polygons = [Polygon([(2, 2), (8, 2), (8, 8), (2, 8)])]
    cell_size = 0.1

    cd = CellularDecomposition(main_polygon, exclusion_polygons, cell_size)
    cd.decompose()
    node_graph = cd.get_node_graph()

    # print(node_graph)

    # Visualize the node graph
    visualize_node_graph(node_graph, main_polygon, exclusion_polygons)