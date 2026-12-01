
from collections import deque


def bfs(graph, source):

    # Number of nodes
    num_nodes = len(graph)

    # Initialize all distances with -1
    distances = [-1] * num_nodes

    # Source distance is zero
    distances[source] = 0

    # Create a queue and add the source
    queue = deque([source])

    # Continue while the queue is not empty
    while queue:

        # Get the first node
        current = queue.popleft()

        # Visit all neighbors
        for neighbor in graph[current]:

            # Check if this neighbor was not visited
            if distances[neighbor] == -1:

                # Calculate its distance
                distances[neighbor] = distances[current] + 1

                # Add it to the queue
                queue.append(neighbor)

    return distances


if __name__ == "__main__":

    graph = {
        0: [1, 2],
        1: [0, 3],
        2: [0, 3, 4],
        3: [1, 2, 4],
        4: [2, 3]
    }

    result = bfs(graph, 0)

    print("Distances from node 0:")
    print(result)
