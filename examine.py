import time
import random
import heapq
from collections import deque
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'DejaVu Sans'

def generate_binary_tree(n, weighted=False):
    """Полное бинарное дерево: родитель вершины i = (i-1)//2."""
    edges = []
    for i in range(1, n):
        parent = (i - 1) // 2
        weight = random.randint(1, 100) if weighted else 1
        edges.append((parent, i, weight))
    return edges

def generate_random_tree(n, weighted=False):
    """Случайное дерево: вершина i соединяется со случайным предком от 0 до i-1."""
    edges = []
    for i in range(1, n):
        parent = random.randint(0, i - 1)
        weight = random.randint(1, 100) if weighted else 1
        edges.append((parent, i, weight))
    return edges

def build_adj_list(n, edges):
    adj = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w))
        adj[v].append((u, w))
    return adj

def build_parent_array(n, edges):
    parent = [-1] * n
    edge_weight = [0] * n
    for u, v, w in edges:
        parent[v] = u
        edge_weight[v] = w
    return parent, edge_weight

def build_lcrs(n, edges):
    lchild  = [-1] * n
    rsib    = [-1] * n
    wlchild = [0]  * n
    wrsib   = [0]  * n
    children = [[] for _ in range(n)]
    for u, v, w in edges:
        children[u].append((v, w))
    for u in range(n):
        if not children[u]:
            continue
        lchild[u]  = children[u][0][0]
        wlchild[u] = children[u][0][1]
        for i in range(len(children[u]) - 1):
            cur = children[u][i][0]
            nxt = children[u][i+1][0]
            rsib[cur]  = nxt
            wrsib[cur] = children[u][i+1][1]
    return lchild, rsib, wlchild, wrsib

def build_array(n, edges):
    weights = [0] * n
    for u, v, w in edges:
        weights[v] = w
    return weights

def precompute_lcrs_parents(n, lchild, rsib, wlchild, wrsib):
    parent_lcrs  = [-1] * n
    wparent_lcrs = [0]  * n
    for u in range(n):
        child = lchild[u]
        w = wlchild[u]
        while child != -1:
            parent_lcrs[child]  = u
            wparent_lcrs[child] = w
            w = wrsib[child]
            child = rsib[child]
    return parent_lcrs, wparent_lcrs

def lcrs_neighbors(u, lchild, rsib, wlchild, wrsib, par, wpar):
    neighbors = []
    child = lchild[u]
    w = wlchild[u]
    while child != -1:
        neighbors.append((child, w))
        w = wrsib[child]
        child = rsib[child]
    if par[u] != -1:
        neighbors.append((par[u], wpar[u]))
    return neighbors

def bfs_adj(adj, start, target):
    n = len(adj)
    visited = [False] * n
    visited[start] = True
    q = deque([start])
    while q:
        u = q.popleft()
        if u == target:
            return
        for v, _ in adj[u]:
            if not visited[v]:
                visited[v] = True
                q.append(v)

def bfs_parent(parent, n, start, target):
    children = [[] for _ in range(n)]
    for i in range(n):
        if parent[i] != -1:
            children[parent[i]].append(i)
    visited = [False] * n
    visited[start] = True
    q = deque([start])
    while q:
        u = q.popleft()
        if u == target:
            return
        for v in children[u]:
            if not visited[v]:
                visited[v] = True
                q.append(v)
        if parent[u] != -1 and not visited[parent[u]]:
            visited[parent[u]] = True
            q.append(parent[u])

def bfs_lcrs(lchild, rsib, wlchild, wrsib, n, start, target):
    par, wpar = precompute_lcrs_parents(n, lchild, rsib, wlchild, wrsib)
    visited = [False] * n
    visited[start] = True
    q = deque([start])
    while q:
        u = q.popleft()
        if u == target:
            return
        for v, _ in lcrs_neighbors(u, lchild, rsib, wlchild, wrsib, par, wpar):
            if not visited[v]:
                visited[v] = True
                q.append(v)

def bfs_array(n, start, target):
    visited = [False] * n
    visited[start] = True
    q = deque([start])
    while q:
        u = q.popleft()
        if u == target:
            return
        for v in [2*u+1, 2*u+2]:
            if v < n and not visited[v]:
                visited[v] = True
                q.append(v)
        if u > 0:
            p = (u - 1) // 2
            if not visited[p]:
                visited[p] = True
                q.append(p)

def dijkstra_adj(adj, start, target):
    n = len(adj)
    dist = [float('inf')] * n
    dist[start] = 0
    pq = [(0, start)]
    while pq:
        d, u = heapq.heappop(pq)
        if u == target:
            return
        if d > dist[u]:
            continue
        for v, w in adj[u]:
            nd = dist[u] + w
            if nd < dist[v]:
                dist[v] = nd
                heapq.heappush(pq, (nd, v))

def dijkstra_parent(parent, edge_weight, n, start, target):
    children = [[] for _ in range(n)]
    for i in range(n):
        if parent[i] != -1:
            children[parent[i]].append((i, edge_weight[i]))
    dist = [float('inf')] * n
    dist[start] = 0
    pq = [(0, start)]
    while pq:
        d, u = heapq.heappop(pq)
        if u == target:
            return
        if d > dist[u]:
            continue
        neighbors = list(children[u])
        if parent[u] != -1:
            neighbors.append((parent[u], edge_weight[u]))
        for v, w in neighbors:
            nd = dist[u] + w
            if nd < dist[v]:
                dist[v] = nd
                heapq.heappush(pq, (nd, v))

def dijkstra_lcrs(lchild, rsib, wlchild, wrsib, n, start, target):
    par, wpar = precompute_lcrs_parents(n, lchild, rsib, wlchild, wrsib)
    dist = [float('inf')] * n
    dist[start] = 0
    pq = [(0, start)]
    while pq:
        d, u = heapq.heappop(pq)
        if u == target:
            return
        if d > dist[u]:
            continue
        for v, w in lcrs_neighbors(u, lchild, rsib, wlchild, wrsib, par, wpar):
            nd = dist[u] + w
            if nd < dist[v]:
                dist[v] = nd
                heapq.heappush(pq, (nd, v))

def dijkstra_array(weights, n, start, target):
    dist = [float('inf')] * n
    dist[start] = 0
    pq = [(0, start)]
    while pq:
        d, u = heapq.heappop(pq)
        if u == target:
            return
        if d > dist[u]:
            continue
        neighbors = []
        for v in [2*u+1, 2*u+2]:
            if v < n:
                neighbors.append((v, weights[v]))
        if u > 0:
            p = (u - 1) // 2
            neighbors.append((p, weights[u]))
        for v, w in neighbors:
            nd = dist[u] + w
            if nd < dist[v]:
                dist[v] = nd
                heapq.heappush(pq, (nd, v))

def lca_adj(adj, n, u, v):
    depth  = [-1] * n
    parent = [-1] * n
    depth[0] = 0
    stack = [0]
    while stack:
        node = stack.pop()
        for nb, _ in adj[node]:
            if depth[nb] == -1:
                depth[nb] = depth[node] + 1
                parent[nb] = node
                stack.append(nb)
    a, b = u, v
    while depth[a] > depth[b]: a = parent[a]
    while depth[b] > depth[a]: b = parent[b]
    while a != b: a = parent[a]; b = parent[b]

def lca_parent(parent, n, u, v):
    # parent[i] < i всегда, поэтому глубина вычисляется за один проход
    depth = [0] * n
    for i in range(1, n):
        depth[i] = depth[parent[i]] + 1
    a, b = u, v
    while depth[a] > depth[b]: a = parent[a]
    while depth[b] > depth[a]: b = parent[b]
    while a != b: a = parent[a]; b = parent[b]

def lca_lcrs(lchild, rsib, n, u, v):
    par, _ = precompute_lcrs_parents(n, lchild, rsib, [0]*n, [0]*n)
    depth = [0] * n
    for i in range(1, n):
        if par[i] != -1:
            depth[i] = depth[par[i]] + 1
    a, b = u, v
    while depth[a] > depth[b]: a = par[a]
    while depth[b] > depth[a]: b = par[b]
    while a != b: a = par[a]; b = par[b]

def lca_array(n, u, v):
    def depth(i):
        d = 0
        while i > 0:
            i = (i - 1) // 2
            d += 1
        return d
    du, dv = depth(u), depth(v)
    a, b = u, v
    while du > dv: a = (a-1)//2; du -= 1
    while dv > du: b = (b-1)//2; dv -= 1
    while a != b: a = (a-1)//2; b = (b-1)//2

def measure(func, runs=3):
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        func()
        times.append(time.perf_counter() - t0)
    return sum(times) / len(times)

sizes        = [100, 500, 1000, 5000, 10000, 50000]
RUNS         = 3
RANDOM_TREES = 5   # сколько случайных деревьев генерировать для усреднения

structs_bin = ['Список смежности', 'Массив родителей',
               'Лев. ребёнок — пр. брат', 'Массив']
structs_rnd = ['Список смежности', 'Массив родителей',
               'Лев. ребёнок — пр. брат']

algs = ['BFS', 'Дейкстра', 'НОП']

# results_bin[alg][struct] = [time per size]
# results_rnd[alg][struct] = [time per size]
results_bin = {a: {s: [] for s in structs_bin} for a in algs}
results_rnd = {a: {s: [] for s in structs_rnd} for a in algs}

print("Полное бинарное дерево...")
for n in sizes:
    print(f"  n = {n}", flush=True)
    random.seed(42)

    edges_uw = generate_binary_tree(n, weighted=False)
    edges_w  = generate_binary_tree(n, weighted=True)

    s, t   = 0, n - 1
    u_q, v_q = n // 3, 2 * n // 3

    adj_uw  = build_adj_list(n, edges_uw)
    adj_w   = build_adj_list(n, edges_w)
    par_uw, wpar_uw = build_parent_array(n, edges_uw)
    par_w,  wpar_w  = build_parent_array(n, edges_w)
    lc_uw, rs_uw, wlc_uw, wrs_uw = build_lcrs(n, edges_uw)
    lc_w,  rs_w,  wlc_w,  wrs_w  = build_lcrs(n, edges_w)
    arr_w = build_array(n, edges_w)

    def add_bin(alg, struct, val):
        results_bin[alg][struct].append(val)

    # BFS
    add_bin('BFS','Список смежности',      measure(lambda: bfs_adj(adj_uw, s, t), RUNS))
    add_bin('BFS','Массив родителей',       measure(lambda: bfs_parent(par_uw, n, s, t), RUNS))
    add_bin('BFS','Лев. ребёнок — пр. брат',measure(lambda: bfs_lcrs(lc_uw, rs_uw, wlc_uw, wrs_uw, n, s, t), RUNS))
    add_bin('BFS','Массив',                 measure(lambda: bfs_array(n, s, t), RUNS))

    # Дейкстра
    add_bin('Дейкстра','Список смежности',      measure(lambda: dijkstra_adj(adj_w, s, t), RUNS))
    add_bin('Дейкстра','Массив родителей',       measure(lambda: dijkstra_parent(par_w, wpar_w, n, s, t), RUNS))
    add_bin('Дейкстра','Лев. ребёнок — пр. брат',measure(lambda: dijkstra_lcrs(lc_w, rs_w, wlc_w, wrs_w, n, s, t), RUNS))
    add_bin('Дейкстра','Массив',                 measure(lambda: dijkstra_array(arr_w, n, s, t), RUNS))

    # НОП
    add_bin('НОП','Список смежности',      measure(lambda: lca_adj(adj_uw, n, u_q, v_q), RUNS))
    add_bin('НОП','Массив родителей',       measure(lambda: lca_parent(par_uw, n, u_q, v_q), RUNS))
    add_bin('НОП','Лев. ребёнок — пр. брат',measure(lambda: lca_lcrs(lc_uw, rs_uw, n, u_q, v_q), RUNS))
    add_bin('НОП','Массив',                 measure(lambda: lca_array(n, u_q, v_q), RUNS))

print("\nСлучайные деревья...")
for n in sizes:
    print(f"  n = {n}", flush=True)

    accum = {a: {s: 0.0 for s in structs_rnd} for a in algs}

    for tree_idx in range(RANDOM_TREES):
        random.seed(tree_idx * 1000 + n)

        edges_uw = generate_random_tree(n, weighted=False)
        edges_w  = generate_random_tree(n, weighted=True)

        s, t     = 0, n - 1
        u_q, v_q = n // 3, 2 * n // 3

        adj_uw  = build_adj_list(n, edges_uw)
        adj_w   = build_adj_list(n, edges_w)
        par_uw, wpar_uw = build_parent_array(n, edges_uw)
        par_w,  wpar_w  = build_parent_array(n, edges_w)
        lc_uw, rs_uw, wlc_uw, wrs_uw = build_lcrs(n, edges_uw)
        lc_w,  rs_w,  wlc_w,  wrs_w  = build_lcrs(n, edges_w)

        # BFS
        accum['BFS']['Список смежности']       += measure(lambda: bfs_adj(adj_uw, s, t), RUNS)
        accum['BFS']['Массив родителей']        += measure(lambda: bfs_parent(par_uw, n, s, t), RUNS)
        accum['BFS']['Лев. ребёнок — пр. брат'] += measure(lambda: bfs_lcrs(lc_uw, rs_uw, wlc_uw, wrs_uw, n, s, t), RUNS)

        # Дейкстра
        accum['Дейкстра']['Список смежности']       += measure(lambda: dijkstra_adj(adj_w, s, t), RUNS)
        accum['Дейкстра']['Массив родителей']        += measure(lambda: dijkstra_parent(par_w, wpar_w, n, s, t), RUNS)
        accum['Дейкстра']['Лев. ребёнок — пр. брат'] += measure(lambda: dijkstra_lcrs(lc_w, rs_w, wlc_w, wrs_w, n, s, t), RUNS)

        # НОП
        accum['НОП']['Список смежности']       += measure(lambda: lca_adj(adj_uw, n, u_q, v_q), RUNS)
        accum['НОП']['Массив родителей']        += measure(lambda: lca_parent(par_uw, n, u_q, v_q), RUNS)
        accum['НОП']['Лев. ребёнок — пр. брат'] += measure(lambda: lca_lcrs(lc_uw, rs_uw, n, u_q, v_q), RUNS)

    for a in algs:
        for s2 in structs_rnd:
            results_rnd[a][s2].append(accum[a][s2] / RANDOM_TREES)

print("\n" + "="*60)
print("БИНАРНОЕ ДЕРЕВО")
for alg in algs:
    print(f"\n{alg}:")
    print(f"{'n':<8}", end="")
    for s in structs_bin:
        print(f"{s[:20]:<22}", end="")
    print()
    for i, n in enumerate(sizes):
        print(f"{n:<8}", end="")
        for s in structs_bin:
            print(f"{results_bin[alg][s][i]:.6f}{'':14}", end="")
        print()

print("\n" + "="*60)
print("СЛУЧАЙНОЕ ДЕРЕВО (среднее по 5 деревьям)")
for alg in algs:
    print(f"\n{alg}:")
    print(f"{'n':<8}", end="")
    for s in structs_rnd:
        print(f"{s[:20]:<22}", end="")
    print()
    for i, n in enumerate(sizes):
        print(f"{n:<8}", end="")
        for s in structs_rnd:
            print(f"{results_rnd[alg][s][i]:.6f}{'':14}", end="")
        print()

colors_bin = ['#1f77b4', '#d62728', '#2ca02c', '#ff7f0e']
colors_rnd = ['#1f77b4', '#d62728', '#2ca02c']
markers    = ['o', 's', '^', 'D']
alg_names  = {'BFS': 'Обход в ширину',
              'Дейкстра': 'Алгоритм Дейкстры',
              'НОП': 'Алгоритм на основе НОП'}

for alg in algs:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(alg_names[alg], fontsize=13)

    # Левый график — бинарное дерево
    for j, s in enumerate(structs_bin):
        ax1.plot(sizes, results_bin[alg][s],
                 marker=markers[j], color=colors_bin[j],
                 label=s, linewidth=1.8)
    ax1.set_title('Полное бинарное дерево')
    ax1.set_xlabel('Количество вершин n')
    ax1.set_ylabel('Время (сек)')
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    # Правый график — случайное дерево
    for j, s in enumerate(structs_rnd):
        ax2.plot(sizes, results_rnd[alg][s],
                 marker=markers[j], color=colors_rnd[j],
                 label=s, linewidth=1.8)
    ax2.set_title(f'Случайное дерево (среднее по {RANDOM_TREES} деревьям)')
    ax2.set_xlabel('Количество вершин n')
    ax2.set_ylabel('Время (сек)')
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    fname = f'результаты_{alg}.png'
    plt.savefig(fname, dpi=150, bbox_inches='tight')
    print(f"Сохранено: {fname}")
    plt.show()