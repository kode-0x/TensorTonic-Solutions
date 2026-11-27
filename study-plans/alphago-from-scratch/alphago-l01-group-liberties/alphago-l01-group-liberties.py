import numpy as np

def go_group_liberties(board: list, row: int, col: int) -> tuple:
    """
    Returns: a tuple of two sorted coordinate lists: group and liberties.
    """
    arr = np.array(board)
    n = len(arr)

    color = arr[row, col]

    visited = set()
    liberties = set()

    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    def dfs(r, c):
        visited.add((r, c))

        for dr, dc in directions:
            nr, nc = r + dr, c + dc

            if 0 <= nr < n and 0 <= nc < n:
                if arr[nr, nc] == color and (nr, nc) not in visited:
                    dfs(nr, nc)

                elif arr[nr, nc] == 0:
                    liberties.add((nr, nc))

    dfs(row, col)

    group = sorted(visited)
    liberties = sorted(liberties)

    return group, liberties