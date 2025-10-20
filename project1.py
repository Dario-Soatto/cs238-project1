import sys
import pandas as pd
import numpy as np
from scipy.special import loggamma
import networkx as nx
import time
import math
import json
from datetime import datetime

# ============================================================================
# UTILITY FUNCTIONS - File I/O
# ============================================================================

def write_gph(dag, idx2names, filename):
    with open(filename, 'w') as f:
        for edge in dag.edges():
            f.write("{}, {}\n".format(idx2names[edge[0]], idx2names[edge[1]]))

def load_graph(gph_file):
    """Parse a .gph file into a dict mapping child to [parents]"""
    graph = {}
    with open(gph_file, 'r') as f:
        for line in f:
            if line.strip():
                parent, child = line.strip().split(',')
                if child not in graph:
                    graph[child] = []
                graph[child].append(parent)
    return graph

def update_results_log(algorithm_name, dataset_name, score, edges, runtime):
    """Log algorithm results to JSON file"""
    import json
    from datetime import datetime
    
    log_file = 'results_log.json'
    
    try:
        with open(log_file, 'r') as f:
            results = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        results = {}
    
    key = f"{algorithm_name}_{dataset_name}"
    
    results[key] = {
        'algorithm': algorithm_name,
        'dataset': dataset_name,
        'score': float(score),
        'edges': int(edges),
        'runtime_seconds': float(runtime),
        'runtime_minutes': float(runtime / 60),
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }
    
    with open(log_file, 'w') as f:
        json.dump(results, f, indent=2, sort_keys=True)
    
    print(f"📊 Results logged to {log_file}")

def load_graph_as_networkx(gph_file, variables):
    """Load .gph file as NetworkX DiGraph"""
    G = nx.DiGraph()
    G.add_nodes_from(variables)
    
    with open(gph_file, 'r') as f:
        for line in f:
            if line.strip():
                parent, child = line.strip().split(',')
                parent = parent.strip()
                child = child.strip()
                G.add_edge(parent, child)
    
    return G

# SCORING FUNCTIONS

def compute_counts(data, variable, parents):
    """
    Returns M matrix
    """
    
    r = data[variable].nunique()
    
    if len(parents) == 0:
        # No parents
        M = np.zeros((1, r))
        for val in range(1, r + 1):
            M[0, val - 1] = (data[variable] == val).sum()
        return M
    
    grouped = data.groupby(parents)
    
    parent_configs = list(grouped.groups.keys())
    M = np.zeros((len(parent_configs), r))
    
    for i, config in enumerate(parent_configs):
        group_data = grouped.get_group(config)
        for val in range(1, r + 1):
            M[i, val - 1] = (group_data[variable] == val).sum()
    
    return M


def bayesian_score_component(M):
    """
    Bayesian score for a single variable
    """
    # Translated from textbook psuedocode
    alpha = np.ones_like(M) 
    
    score = 0.0
    score += np.sum(loggamma(alpha + M))
    score -= np.sum(loggamma(alpha))
    score += np.sum(loggamma(alpha.sum(axis=1)))
    score -= np.sum(loggamma(alpha.sum(axis=1) + M.sum(axis=1)))
    
    return score

def bayesian_score(data, graph):
    """
    Bayesian score for full network using scoring function for each variable
    """
    total_score = 0.0
    
    for variable in data.columns:
        parents = graph.get(variable, [])  # Empty list if no parents
        M = compute_counts(data, variable, parents)
        score = bayesian_score_component(M)
        total_score += score
    
    return total_score

def bayesian_score_single_variable(data, variable, parents):
    """
    Bayesian score for a single variable given its parents.
    Used for efficient incremental scoring
    
    """
    M = compute_counts(data, variable, parents)
    return bayesian_score_component(M)

def graph_to_dict(graph, variables):
    """
    Convert NetworkX DiGraph to dictionary format.
    
    """
    graph_dict = {var: [] for var in variables}
    for edge in graph.edges():
        parent, child = edge
        graph_dict[child].append(parent)
    return graph_dict

# STRUCTURE LEARNING ALGORITHMS
#######################################################################

def random_dag(variables, edge_probability=0.3, max_parents=None):
    """
    Random DAG for baseline
    """
    G = nx.DiGraph()
    G.add_nodes_from(variables)
    
    graph_dict = {var: [] for var in variables}
    
   
    for i, child in enumerate(variables):
        possible_parents = variables[:i]
        
        for parent in possible_parents:
            if max_parents is not None and len(graph_dict[child]) >= max_parents:
                break
            
            if np.random.random() < edge_probability:
                G.add_edge(parent, child)
                graph_dict[child].append(parent)
    
    return G, graph_dict


def k2_search(data, ordering, max_parents=None):
    """
    K2 algorithm
    """
    G = nx.DiGraph()
    G.add_nodes_from(ordering)
    
    
    graph_dict = {var: [] for var in data.columns}
    
    
    for k, i in enumerate(ordering[1:], start=1):
        y_i = bayesian_score_single_variable(data, i, graph_dict[i])
        while True:
            if max_parents is not None and len(graph_dict[i]) >= max_parents:
                break
            
            y_i_best = -np.inf
            j_best = None
            
            for j in ordering[:k]:
                if j in graph_dict[i]:
                    continue
                
                graph_dict[i].append(j)
                y_i_prime = bayesian_score_single_variable(data, i, graph_dict[i])
                
                if y_i_prime > y_i_best:
                    y_i_best = y_i_prime
                    j_best = j
                
                # Remove the added edge
                graph_dict[i].remove(j)
            
            if y_i_best > y_i:
                y_i = y_i_best  # Update score
                graph_dict[i].append(j_best)
                G.add_edge(j_best, i)
            else:
                break
    
    return G, graph_dict


def rand_graph_neighbor(G, variables):
    """
    Create a random neighbor by adding, removing, or reversing a single edge.
    Helper function for local search
    """
    n = len(variables)
    
    G_prime = G.copy()
    
    i = np.random.randint(0, n)
    j = (i + np.random.randint(1, n)) % n
    
    node_i = variables[i]
    node_j = variables[j]
    
    has_edge_ij = G.has_edge(node_i, node_j)
    has_edge_ji = G.has_edge(node_j, node_i)
    
    possible_ops = []
    
    if has_edge_ij:
        possible_ops.append('remove')
        possible_ops.append('reverse')
    else:
        possible_ops.append('add')
    
    if has_edge_ji and not has_edge_ij:
        possible_ops.append('reverse_ji')
    
    operation = np.random.choice(possible_ops)
    
    if operation == 'add':
        G_prime.add_edge(node_i, node_j)
    elif operation == 'remove':
        G_prime.remove_edge(node_i, node_j)
    elif operation == 'reverse':
        G_prime.remove_edge(node_i, node_j)
        G_prime.add_edge(node_j, node_i)
    elif operation == 'reverse_ji':
        G_prime.remove_edge(node_j, node_i)
        G_prime.add_edge(node_i, node_j)
    
    return G_prime


def local_directed_graph_search(data, G_init, k_max=1000):
    """
    Random local search for Bayesian network
    Picks one random neighbor per iteration, accepts if it improves.
    
    """
    variables = list(data.columns)
    G = G_init.copy()
    
    graph_dict = graph_to_dict(G, variables)
    
    variable_scores = {}
    for var in variables:
        variable_scores[var] = bayesian_score_single_variable(data, var, graph_dict[var])
    y = sum(variable_scores.values())
    
    for k in range(k_max):
        # Call to helper
        G_prime = rand_graph_neighbor(G, variables)
        
        if not nx.is_directed_acyclic_graph(G_prime):
            continue
        
        # Find which edge changed
        edges_added = set(G_prime.edges()) - set(G.edges())
        edges_removed = set(G.edges()) - set(G_prime.edges())
        
        # Get the child node(s) affected for efficient scoring
        affected_children = set()
        for parent, child in edges_added:
            affected_children.add(child)
        for parent, child in edges_removed:
            affected_children.add(child)
        
        # Compute new score
        graph_dict_prime = graph_to_dict(G_prime, variables)
        y_prime = y
        for child in affected_children:
            old_score = variable_scores[child]
            new_score = bayesian_score_single_variable(data, child, graph_dict_prime[child])
            y_prime = y_prime - old_score + new_score
        
        # Accept if improvement
        if y_prime > y:
            y = y_prime
            G = G_prime
            graph_dict = graph_dict_prime
            for child in affected_children:
                variable_scores[child] = bayesian_score_single_variable(data, child, graph_dict[child])
    
    return G, graph_dict


def greedy_hill_climbing(data, G_init, k_max=1000):
    """
    Greedy hill climbing for Bayesian network
    Evaluates all neighbors and picks best one
    """
    variables = list(data.columns)
    G = G_init.copy()
    
    graph_dict = graph_to_dict(G, variables)
    
    variable_scores = {}
    for var in variables:
        variable_scores[var] = bayesian_score_single_variable(data, var, graph_dict[var])
    y = sum(variable_scores.values())
    
    for k in range(k_max):
        # Difference from local
        best_score = y
        best_G = None
        best_graph_dict = None
        best_affected_children = None
        
        n = len(variables)
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                
                node_i = variables[i]
                node_j = variables[j]
                
                has_edge_ij = G.has_edge(node_i, node_j)
                has_edge_ji = G.has_edge(node_j, node_i)
                
                operations = []
                if has_edge_ij:
                    operations.extend(['remove', 'reverse'])
                else:
                    operations.append('add')
                if has_edge_ji and not has_edge_ij:
                    operations.append('reverse_ji')
                
                for operation in operations:
                    G_prime = G.copy()
                    
                    if operation == 'add':
                        G_prime.add_edge(node_i, node_j)
                    elif operation == 'remove':
                        G_prime.remove_edge(node_i, node_j)
                    elif operation == 'reverse':
                        G_prime.remove_edge(node_i, node_j)
                        G_prime.add_edge(node_j, node_i)
                    elif operation == 'reverse_ji':
                        G_prime.remove_edge(node_j, node_i)
                        G_prime.add_edge(node_i, node_j)
                    
                    if not nx.is_directed_acyclic_graph(G_prime):
                        continue
                    
                    edges_added = set(G_prime.edges()) - set(G.edges())
                    edges_removed = set(G.edges()) - set(G_prime.edges())
                    
                    affected_children = set()
                    for parent, child in edges_added:
                        affected_children.add(child)
                    for parent, child in edges_removed:
                        affected_children.add(child)
                    
                    graph_dict_prime = graph_to_dict(G_prime, variables)
                    y_prime = y
                    for child in affected_children:
                        old_score = variable_scores[child]
                        new_score = bayesian_score_single_variable(data, child, graph_dict_prime[child])
                        y_prime = y_prime - old_score + new_score
                    
                    if y_prime > best_score:
                        best_score = y_prime
                        best_G = G_prime
                        best_graph_dict = graph_dict_prime
                        best_affected_children = affected_children
        
        if best_score > y:
            y = best_score
            G = best_G
            graph_dict = best_graph_dict
            for child in best_affected_children:
                variable_scores[child] = bayesian_score_single_variable(data, child, graph_dict[child])
        else:
            # No improvement means converged
            print(f"Greedy hill climbing converged after {k} iterations")
            break
    
    return G, graph_dict

def simulated_annealing(data, G_init, k_max=1000, initial_temp=100, cooling='exponential'):
    """
    Simulated annealing for Bayesian network
    Accepts worse neighbors probabilistically to avoid local optima.
    """
    variables = list(data.columns)
    G = G_init.copy()
    
    graph_dict = graph_to_dict(G, variables)
    
    variable_scores = {}
    for var in variables:
        variable_scores[var] = bayesian_score_single_variable(data, var, graph_dict[var])
    y = sum(variable_scores.values())
    
    # Track best solution (only needed for SA due to randomness)
    best_y = y
    best_G = G.copy()
    best_graph_dict = graph_dict.copy()
    
    temperature = initial_temp
    accepted_moves = 0
    rejected_moves = 0
    
    for k in range(k_max):
        G_prime = rand_graph_neighbor(G, variables)
        
        if not nx.is_directed_acyclic_graph(G_prime):
            continue
        
        edges_added = set(G_prime.edges()) - set(G.edges())
        edges_removed = set(G.edges()) - set(G_prime.edges())
        
        affected_children = set()
        for parent, child in edges_added:
            affected_children.add(child)
        for parent, child in edges_removed:
            affected_children.add(child)
        
        graph_dict_prime = graph_to_dict(G_prime, variables)
        y_prime = y
        for child in affected_children:
            old_score = variable_scores[child]
            new_score = bayesian_score_single_variable(data, child, graph_dict_prime[child])
            y_prime = y_prime - old_score + new_score
        
        delta = y_prime - y
        
        if delta > 0:
            # Always accept improvements
            accept = True
            accepted_moves += 1
        elif temperature > 0:
            # Accept worse neighbors probabilistically
            acceptance_prob = np.exp(delta / temperature)
            if np.random.random() < acceptance_prob:
                accept = True
                accepted_moves += 1
            else:
                accept = False
                rejected_moves += 1
        else:
            accept = False
            rejected_moves += 1
        
        # Apply acceptance
        if accept:
            y = y_prime
            G = G_prime
            graph_dict = graph_dict_prime
            # Update variable scores for affected children
            for child in affected_children:
                variable_scores[child] = bayesian_score_single_variable(data, child, graph_dict[child])
            
            if y > best_y:
                best_y = y
                best_G = G.copy()
                best_graph_dict = graph_dict.copy()
        
        # Cool down temperature with multiple options
        if cooling == 'linear':
            temperature = initial_temp * (1 - k / k_max)
        elif cooling == 'exponential':
            temperature = initial_temp * (0.95 ** k)
        elif cooling == 'logarithmic':
            temperature = initial_temp / (1 + np.log(1 + k))
    
    total_moves = accepted_moves + rejected_moves
    if total_moves > 0:
        print(f"SA accepted {accepted_moves}/{total_moves} moves ({100*accepted_moves/total_moves:.1f}%)")
    
    # Return best solution found not necessarily the last one
    return best_G, best_graph_dict

# HIGH-LEVEL COMPUTE FUNCTIONS
###########################################################

def compute(infile, outfile):
    """
    Function to use k2
    """
    
    print(f"Loading data from {infile}...")
    data = pd.read_csv(infile)
    
    
    variables = list(data.columns)
    print(f"Variables: {variables}")
    print(f"Number of variables: {len(variables)}")
    
   
    ordering = variables
    max_parents = max(1, int(math.log2(len(variables)) * 3))
    
    print(f"Algorithm: K2")
    print(f"Ordering: {ordering}")
    print(f"Max parents per node: {max_parents}")
    
    
    G_init = nx.DiGraph()
    G_init.add_nodes_from(variables)
    graph_dict_init = graph_to_dict(G_init, variables)
    initial_score = bayesian_score(data, graph_dict_init)
    print(f"Initial Bayesian score: {initial_score}")
    
    print(f"Running K2 algorithm...")
    start_time = time.time()
    G, graph_dict = k2_search(data, ordering, max_parents=max_parents)
    end_time = time.time()
    elapsed_time = end_time - start_time

    final_score = bayesian_score(data, graph_dict)
    print(f"Final Bayesian score: {final_score}")
    print(f"Score improvement: {final_score - initial_score:.2f}")
    print(f"Number of edges: {G.number_of_edges()}")
    print(f"⏱️  Algorithm completed in {elapsed_time:.2f} seconds ({elapsed_time/60:.2f} minutes)")
    
    print(f"Writing graph to {outfile}...")
    with open(outfile, 'w') as f:
        for edge in G.edges():
            f.write(f"{edge[0]},{edge[1]}\n")
    
    print("Done!")
    
    dataset_name = infile.split('/')[-1].replace('.csv', '')
    update_results_log('k2', dataset_name, final_score, G.number_of_edges(), elapsed_time)


def compute_random_baseline(infile, outfile):
    """
    Random graph as baseline
    """

    print(f"Loading data from {infile}...")
    data = pd.read_csv(infile)
    
    variables = list(data.columns)
    print(f"Variables: {variables}")
    print(f"Number of variables: {len(variables)}")
    
    if len(variables) <= 10:
        max_parents = 3
        edge_prob = 0.3
    elif len(variables) <= 20:
        max_parents = 3
        edge_prob = 0.2
    else:
        max_parents = 2
        edge_prob = 0.1
    
    print(f"Algorithm: Random DAG")
    print(f"Edge probability: {edge_prob}")
    print(f"Max parents per node: {max_parents}")
    
    G_init = nx.DiGraph()
    G_init.add_nodes_from(variables)
    graph_dict_init = graph_to_dict(G_init, variables)
    initial_score = bayesian_score(data, graph_dict_init)
    print(f"Initial Bayesian score: {initial_score}")
    
    print(f"Generating random DAG...")
    start_time = time.time()
    G, graph_dict = random_dag(variables, edge_probability=edge_prob, max_parents=max_parents)
    end_time = time.time()
    elapsed_time = end_time - start_time
    
    final_score = bayesian_score(data, graph_dict)
    print(f"Final Bayesian score: {final_score}")
    print(f"Score improvement: {final_score - initial_score:.2f}")
    print(f"Number of edges: {G.number_of_edges()}")
    print(f"⏱️  Algorithm completed in {elapsed_time:.2f} seconds ({elapsed_time/60:.2f} minutes)")
    
    print(f"Writing graph to {outfile}...")
    with open(outfile, 'w') as f:
        for edge in G.edges():
            f.write(f"{edge[0]},{edge[1]}\n")
    
    print("Done!")
    
    dataset_name = infile.split('/')[-1].replace('.csv', '')
    update_results_log('random', dataset_name, final_score, G.number_of_edges(), elapsed_time)
    
    return final_score, G


def compute_local_search(infile, outfile, k_max=1000, initial_graph=None):
    """
    Main function to use local search
    
    """
    print(f"Loading data from {infile}...")
    data = pd.read_csv(infile)
    
    variables = list(data.columns)
    print(f"Variables: {variables}")
    print(f"Number of variables: {len(variables)}")
    
    if initial_graph is None:
        G_init = nx.DiGraph()
        G_init.add_nodes_from(variables)
        print(f"Algorithm: Local Search")
        print(f"Starting graph: Empty graph")
    else:
        G_init = initial_graph
        print(f"Algorithm: Local Search")
        print(f"Starting graph: Provided graph with {G_init.number_of_edges()} edges")
    
    print(f"Max iterations: {k_max}")
    
    graph_dict_init = graph_to_dict(G_init, variables)
    initial_score = bayesian_score(data, graph_dict_init)
    print(f"Initial Bayesian score: {initial_score}")
    
    print(f"Running local search...")
    start_time = time.time()
    G, graph_dict = local_directed_graph_search(data, G_init, k_max=k_max)
    end_time = time.time()
    elapsed_time = end_time - start_time

    final_score = bayesian_score(data, graph_dict)
    print(f"Final Bayesian score: {final_score}")
    print(f"Score improvement: {final_score - initial_score:.2f}")
    print(f"Number of edges: {G.number_of_edges()}")
    print(f"⏱️  Algorithm completed in {elapsed_time:.2f} seconds ({elapsed_time/60:.2f} minutes)")
    
    print(f"Writing graph to {outfile}...")
    with open(outfile, 'w') as f:
        for edge in G.edges():
            f.write(f"{edge[0]},{edge[1]}\n")
    
    print("Done!")
    
    dataset_name = infile.split('/')[-1].replace('.csv', '')
    update_results_log('local', dataset_name, final_score, G.number_of_edges(), elapsed_time)
    
    return final_score, G

def compute_greedy_hill_climbing(infile, outfile, k_max=1000, initial_graph=None):
    """
    Main function for greedy hill climbing 
    
    """
    print(f"Loading data from {infile}...")
    data = pd.read_csv(infile)
    
    # Get variable names
    variables = list(data.columns)
    print(f"Variables: {variables}")
    print(f"Number of variables: {len(variables)}")
    
    # Create initial graph (empty or provided)
    if initial_graph is None:
        G_init = nx.DiGraph()
        G_init.add_nodes_from(variables)
        print(f"Algorithm: Greedy Hill Climbing")
        print(f"Starting graph: Empty graph")
    else:
        G_init = initial_graph
        print(f"Algorithm: Greedy Hill Climbing")
        print(f"Starting graph: Provided graph with {G_init.number_of_edges()} edges")
    
    print(f"Max iterations: {k_max}")
    
    graph_dict_init = graph_to_dict(G_init, variables)
    initial_score = bayesian_score(data, graph_dict_init)
    print(f"Initial Bayesian score: {initial_score}")
    
    print(f"Running greedy hill climbing...")
    start_time = time.time()
    G, graph_dict = greedy_hill_climbing(data, G_init, k_max=k_max)
    end_time = time.time()
    elapsed_time = end_time - start_time

    final_score = bayesian_score(data, graph_dict)
    print(f"Final Bayesian score: {final_score}")
    print(f"Score improvement: {final_score - initial_score:.2f}")
    print(f"Number of edges: {G.number_of_edges()}")
    print(f"⏱️  Algorithm completed in {elapsed_time:.2f} seconds ({elapsed_time/60:.2f} minutes)")
    
    print(f"Writing graph to {outfile}...")
    with open(outfile, 'w') as f:
        for edge in G.edges():
            f.write(f"{edge[0]},{edge[1]}\n")
    
    print("Done!")
    
    dataset_name = infile.split('/')[-1].replace('.csv', '')
    update_results_log('greedy', dataset_name, final_score, G.number_of_edges(), elapsed_time)
    
    return final_score, G

def compute_simulated_annealing(infile, outfile, k_max=1000, initial_temp=100, cooling='exponential', initial_graph=None):
    """
    Main function to learn structure using simulated annealing and write output.
    
    Args:
        infile: Input CSV file
        outfile: Output GPH file
        k_max: Maximum number of iterations for simulated annealing
        initial_temp: Starting temperature for annealing
        cooling: Cooling schedule ('linear', 'exponential', or 'logarithmic')
        initial_graph: Initial graph (if None, start with empty graph)
    """
    print(f"Loading data from {infile}...")
    data = pd.read_csv(infile)
    
    variables = list(data.columns)
    print(f"Variables: {variables}")
    print(f"Number of variables: {len(variables)}")
    
    if initial_graph is None:
        G_init = nx.DiGraph()
        G_init.add_nodes_from(variables)
        print(f"Algorithm: Simulated Annealing")
        print(f"Starting graph: Empty graph")
    else:
        G_init = initial_graph
        print(f"Algorithm: Simulated Annealing")
        print(f"Starting graph: Provided graph with {G_init.number_of_edges()} edges")
    
    print(f"Max iterations: {k_max}")
    print(f"Initial temperature: {initial_temp}")
    print(f"Cooling schedule: {cooling}")
    
    graph_dict_init = graph_to_dict(G_init, variables)
    initial_score = bayesian_score(data, graph_dict_init)
    print(f"Initial Bayesian score: {initial_score}")
    
    print(f"Running simulated annealing...")
    start_time = time.time()
    G, graph_dict = simulated_annealing(data, G_init, k_max=k_max, initial_temp=initial_temp, cooling=cooling)
    end_time = time.time()
    elapsed_time = end_time - start_time

    final_score = bayesian_score(data, graph_dict)
    print(f"Final Bayesian score: {final_score}")
    print(f"Score improvement: {final_score - initial_score:.2f}")
    print(f"Number of edges: {G.number_of_edges()}")
    print(f"⏱️  Algorithm completed in {elapsed_time:.2f} seconds ({elapsed_time/60:.2f} minutes)")
    
    print(f"Writing graph to {outfile}...")
    with open(outfile, 'w') as f:
        for edge in G.edges():
            f.write(f"{edge[0]},{edge[1]}\n")
    
    print("Done!")
    
    dataset_name = infile.split('/')[-1].replace('.csv', '')
    update_results_log('simulated-annealing', dataset_name, final_score, G.number_of_edges(), elapsed_time)
    
    return final_score, G

def compute_k2_multiple_orderings(infile, outfile, num_orderings=5):
    """
    Run K2 algorithm with multiple different orderings and keep the best result.
    5 by default
    
    """
    print(f"Loading data from {infile}...")
    data = pd.read_csv(infile)
    
    variables = list(data.columns)
    print(f"Variables: {variables}")
    print(f"Number of variables: {len(variables)}")
    
    max_parents = max(1, int(math.log2(len(variables)) * 3))
    
    print(f"Algorithm: K2 with Multiple Orderings")
    print(f"Number of orderings to try: {num_orderings}")
    print(f"Max parents per node: {max_parents}")
    
    G_init = nx.DiGraph()
    G_init.add_nodes_from(variables)
    graph_dict_init = graph_to_dict(G_init, variables)
    initial_score = bayesian_score(data, graph_dict_init)
    print(f"Initial Bayesian score: {initial_score}")
    
    print(f"Running K2 with multiple orderings...")
    print("-" * 60)
    
    best_score = -np.inf
    best_G = None
    best_graph_dict = None
    best_ordering = None
    
    total_start_time = time.time()
    
    orderings_to_try = []
    
    # 1 Original ordering (as in CSV)
    orderings_to_try.append(("Original", variables.copy()))
    
    # 2 Reverse ordering
    orderings_to_try.append(("Reverse", variables[::-1]))
    
    # 3 Random orderings
    for i in range(num_orderings - 2):
        random_ordering = variables.copy()
        np.random.shuffle(random_ordering)
        orderings_to_try.append((f"Random-{i+1}", random_ordering))
    
    # Try each ordering
    for ordering_name, ordering in orderings_to_try:
        print(f"\n[{ordering_name}] Ordering: {ordering}")
        
        iter_start = time.time()
        G, graph_dict = k2_search(data, ordering, max_parents=max_parents)
        iter_end = time.time()
        iter_time = iter_end - iter_start
        
        score = bayesian_score(data, graph_dict)
        edges = G.number_of_edges()
        
        print(f"[{ordering_name}] Score: {score:.2f} | Edges: {edges} | Time: {iter_time:.2f}s", end="")
        
        if score > best_score:
            best_score = score
            best_G = G
            best_graph_dict = graph_dict
            best_ordering = ordering_name
            print(" ← NEW BEST!")
        else:
            print()
    
    total_end_time = time.time()
    total_elapsed = total_end_time - total_start_time
    
    print("-" * 60)
    print(f"\nBest result from: {best_ordering}")
    print(f"Final Bayesian score: {best_score}")
    print(f"Score improvement: {best_score - initial_score:.2f}")
    print(f"Number of edges: {best_G.number_of_edges()}")
    print(f"⏱️  Algorithm completed in {total_elapsed:.2f} seconds ({total_elapsed/60:.2f} minutes)")
    
    print(f"Writing graph to {outfile}...")
    with open(outfile, 'w') as f:
        for edge in best_G.edges():
            f.write(f"{edge[0]},{edge[1]}\n")
    
    print("Done!")
    
    dataset_name = infile.split('/')[-1].replace('.csv', '')
    update_results_log('k2-multi', dataset_name, best_score, best_G.number_of_edges(), total_elapsed)
    
    return best_score, best_G

def compute_k2_multi_plus_local(infile, outfile, num_orderings=10, k_max_local=5000, initial_gph=None):
    """
    Run K2 with multiple orderings, then refine with local search.
    Skips k2 if graph provided
    """
    print(f"Loading data from {infile}...")
    data = pd.read_csv(infile)
    
    variables = list(data.columns)
    print(f"Variables: {variables}")
    print(f"Number of variables: {len(variables)}")
    
    max_parents = max(1, int(math.log2(len(variables)) * 3))
    
    G_init = nx.DiGraph()
    G_init.add_nodes_from(variables)
    graph_dict_init = graph_to_dict(G_init, variables)
    initial_score = bayesian_score(data, graph_dict_init)
    print(f"Initial Bayesian score: {initial_score}")
    
    if initial_gph is not None:
        print(f"\n⚡ Skipping K2 phase - loading graph from {initial_gph}")
        best_k2_G = load_graph_as_networkx(initial_gph, variables)
        best_k2_graph_dict = graph_to_dict(best_k2_G, variables)
        best_k2_score = bayesian_score(data, best_k2_graph_dict)
        print(f"Loaded graph: {best_k2_G.number_of_edges()} edges, score: {best_k2_score:.2f}")
        phase1_time = 0
        best_ordering_name = "Loaded from file"
    else:
        # First run k2
        print(f"Algorithm: K2 Multiple Orderings + Local Search Refinement")
        print(f"Number of K2 orderings to try: {num_orderings}")
        print(f"Max parents per node: {max_parents}")
        
        best_k2_score = -np.inf
        best_k2_G = None
        best_k2_graph_dict = None
        best_ordering_name = None
        
        phase1_start = time.time()
        
        orderings_to_try = []
        orderings_to_try.append(("Original", variables.copy()))
        orderings_to_try.append(("Reverse", variables[::-1]))
        
        for i in range(num_orderings - 2):
            random_ordering = variables.copy()
            np.random.shuffle(random_ordering)
            orderings_to_try.append((f"Random-{i+1}", random_ordering))
        
        for ordering_name, ordering in orderings_to_try:
            print(f"\n[{ordering_name}] Ordering: {ordering}")
            
            iter_start = time.time()
            G, graph_dict = k2_search(data, ordering, max_parents=max_parents)
            iter_end = time.time()
            iter_time = iter_end - iter_start
            
            score = bayesian_score(data, graph_dict)
            edges = G.number_of_edges()
            
            print(f"[{ordering_name}] Score: {score:.2f} | Edges: {edges} | Time: {iter_time:.2f}s", end="")
            
            if score > best_k2_score:
                best_k2_score = score
                best_k2_G = G
                best_k2_graph_dict = graph_dict
                best_ordering_name = ordering_name
                print(" ← NEW BEST!")
            else:
                print()
        
        phase1_end = time.time()
        phase1_time = phase1_end - phase1_start
        
        print("-" * 60)
        print(f"Phase 1 Complete | Best: {best_ordering_name} | Score: {best_k2_score:.2f} | Time: {phase1_time:.2f}s")
        print(f"Improvement from K2: {best_k2_score - initial_score:.2f}")
    
    # Then run local search
    print("\n" + "=" * 60)
    print("PHASE 2: Local Search Refinement")
    print("=" * 60)
    print(f"Starting from best K2 graph ({best_k2_G.number_of_edges()} edges)")
    print(f"Running local search with {k_max_local} iterations...")
    
    phase2_start = time.time()
    final_G, final_graph_dict = local_directed_graph_search(data, best_k2_G, k_max=k_max_local)
    phase2_end = time.time()
    phase2_time = phase2_end - phase2_start
    
    final_score = bayesian_score(data, final_graph_dict)
    
    print("-" * 60)
    print(f"Phase 2 Complete | Final Score: {final_score:.2f} | Time: {phase2_time:.2f}s")
    print(f"Improvement from local search: {final_score - best_k2_score:.2f}")
    
    total_time = phase1_time + phase2_time
    print("\n" + "=" * 60)
    print("FINAL SUMMARY")
    print("=" * 60)
    print(f"Initial score (empty graph): {initial_score:.2f}")
    print(f"After K2 (best of {num_orderings}): {best_k2_score:.2f} (+{best_k2_score - initial_score:.2f})")
    print(f"After local search: {final_score:.2f} (+{final_score - best_k2_score:.2f})")
    print(f"Total improvement: {final_score - initial_score:.2f}")
    print(f"Number of edges: {final_G.number_of_edges()}")
    print(f"⏱️  Total time: {total_time:.2f} seconds ({total_time/60:.2f} minutes)")
    print("=" * 60)
    
    print(f"\nWriting graph to {outfile}...")
    with open(outfile, 'w') as f:
        for edge in final_G.edges():
            f.write(f"{edge[0]},{edge[1]}\n")
    
    print("Done!")
    
    dataset_name = infile.split('/')[-1].replace('.csv', '')
    update_results_log('k2-multi-local', dataset_name, final_score, final_G.number_of_edges(), total_time)
    
    return final_score, final_G


def compute_k2_multi_plus_greedy(infile, outfile, num_orderings=10, k_max_local=5000, initial_gph=None):
    """
    Run K2 with multiple orderings, then refine with greedy hill climbing.
    
    """
    print(f"Loading data from {infile}...")
    data = pd.read_csv(infile)
    
    variables = list(data.columns)
    print(f"Variables: {variables}")
    print(f"Number of variables: {len(variables)}")
    
    max_parents = max(1, int(math.log2(len(variables)) * 3))
    
    print(f"Algorithm: K2 Multiple Orderings + Greedy Hill Climbing Refinement")
    print(f"Number of K2 orderings to try: {num_orderings}")
    print(f"Max parents per node: {max_parents}")
    print(f"Greedy hill climbing max iterations: {k_max_local}")
    
    G_init = nx.DiGraph()
    G_init.add_nodes_from(variables)
    graph_dict_init = graph_to_dict(G_init, variables)
    initial_score = bayesian_score(data, graph_dict_init)
    print(f"Initial Bayesian score: {initial_score}")
    
    if initial_gph is not None:
        print(f"\n⚡ Skipping K2 phase - loading graph from {initial_gph}")
        best_k2_G = load_graph_as_networkx(initial_gph, variables)
        best_k2_graph_dict = graph_to_dict(best_k2_G, variables)
        best_k2_score = bayesian_score(data, best_k2_graph_dict)
        print(f"Loaded graph: {best_k2_G.number_of_edges()} edges, score: {best_k2_score:.2f}")
        phase1_time = 0
        best_ordering_name = "Loaded from file"
    else:
        # First run k2
        print(f"Algorithm: K2 Multiple Orderings + Greedy Hill Climbing Refinement")
        print(f"Number of K2 orderings to try: {num_orderings}")
        print(f"Max parents per node: {max_parents}")
        print(f"Greedy hill climbing max iterations: {k_max_local}")
        
        print("\n" + "=" * 60)
        print("PHASE 1: K2 with Multiple Orderings")
        print("=" * 60)
        
        best_k2_score = -np.inf
        best_k2_G = None
        best_k2_graph_dict = None
        best_ordering_name = None
        
        phase1_start = time.time()
        
        orderings_to_try = []
        orderings_to_try.append(("Original", variables.copy()))
        orderings_to_try.append(("Reverse", variables[::-1]))
        
        for i in range(num_orderings - 2):
            random_ordering = variables.copy()
            np.random.shuffle(random_ordering)
            orderings_to_try.append((f"Random-{i+1}", random_ordering))
        
        for ordering_name, ordering in orderings_to_try:
            print(f"\n[{ordering_name}] Ordering: {ordering}")
            
            iter_start = time.time()
            G, graph_dict = k2_search(data, ordering, max_parents=max_parents)
            iter_end = time.time()
            iter_time = iter_end - iter_start
            
            score = bayesian_score(data, graph_dict)
            edges = G.number_of_edges()
            
            print(f"[{ordering_name}] Score: {score:.2f} | Edges: {edges} | Time: {iter_time:.2f}s", end="")
            
            if score > best_k2_score:
                best_k2_score = score
                best_k2_G = G
                best_k2_graph_dict = graph_dict
                best_ordering_name = ordering_name
                print(" ← NEW BEST!")
            else:
                print()
        
        phase1_end = time.time()
        phase1_time = phase1_end - phase1_start
        
        print("-" * 60)
        print(f"Phase 1 Complete | Best: {best_ordering_name} | Score: {best_k2_score:.2f} | Time: {phase1_time:.2f}s")
        print(f"Improvement from K2: {best_k2_score - initial_score:.2f}")
    
    # Then do greedy hill climbing

    print("\n" + "=" * 60)
    print("PHASE 2: Greedy Hill Climbing Refinement")
    print("=" * 60)
    print(f"Starting from best K2 graph ({best_k2_G.number_of_edges()} edges)")
    print(f"Running greedy hill climbing with max {k_max_local} iterations...")
    
    phase2_start = time.time()
    final_G, final_graph_dict = greedy_hill_climbing(data, best_k2_G, k_max=k_max_local)
    phase2_end = time.time()
    phase2_time = phase2_end - phase2_start
    
    final_score = bayesian_score(data, final_graph_dict)
    
    print("-" * 60)
    print(f"Phase 2 Complete | Final Score: {final_score:.2f} | Time: {phase2_time:.2f}s")
    print(f"Improvement from greedy hill climbing: {final_score - best_k2_score:.2f}")
    
    
    total_time = phase1_time + phase2_time
    print("\n" + "=" * 60)
    print("FINAL SUMMARY")
    print("=" * 60)
    print(f"Initial score (empty graph): {initial_score:.2f}")
    print(f"After K2 (best of {num_orderings}): {best_k2_score:.2f} (+{best_k2_score - initial_score:.2f})")
    print(f"After greedy hill climbing: {final_score:.2f} (+{final_score - best_k2_score:.2f})")
    print(f"Total improvement: {final_score - initial_score:.2f}")
    print(f"Number of edges: {final_G.number_of_edges()}")
    print(f"⏱️  Total time: {total_time:.2f} seconds ({total_time/60:.2f} minutes)")
    print("=" * 60)
    
    print(f"\nWriting graph to {outfile}...")
    with open(outfile, 'w') as f:
        for edge in final_G.edges():
            f.write(f"{edge[0]},{edge[1]}\n")
    
    print("Done!")
    
    dataset_name = infile.split('/')[-1].replace('.csv', '')
    update_results_log('k2-multi-greedy', dataset_name, final_score, final_G.number_of_edges(), total_time)
    
    return final_score, final_G

def compute_k2_multi_plus_annealing(infile, outfile, num_orderings=10, k_max_sa=5000, initial_temp=100, cooling='exponential', initial_gph=None):
    """
    Run K2 with multiple orderings, then refine with simulated annealing.
    
    """
    print(f"Loading data from {infile}...")
    data = pd.read_csv(infile)
    
    variables = list(data.columns)
    print(f"Variables: {variables}")
    print(f"Number of variables: {len(variables)}")
    
    max_parents = max(1, int(math.log2(len(variables)) * 3))
    
    print(f"Algorithm: K2 Multiple Orderings + Simulated Annealing Refinement")
    print(f"Number of K2 orderings to try: {num_orderings}")
    print(f"Max parents per node: {max_parents}")
    print(f"Simulated annealing iterations: {k_max_sa}")
    print(f"Initial temperature: {initial_temp}")
    print(f"Cooling schedule: {cooling}")
    
    G_init = nx.DiGraph()
    G_init.add_nodes_from(variables)
    graph_dict_init = graph_to_dict(G_init, variables)
    initial_score = bayesian_score(data, graph_dict_init)
    print(f"Initial Bayesian score: {initial_score}")
    
    if initial_gph is not None:
        print(f"\n⚡ Skipping K2 phase - loading graph from {initial_gph}")
        best_k2_G = load_graph_as_networkx(initial_gph, variables)
        best_k2_graph_dict = graph_to_dict(best_k2_G, variables)
        best_k2_score = bayesian_score(data, best_k2_graph_dict)
        print(f"Loaded graph: {best_k2_G.number_of_edges()} edges, score: {best_k2_score:.2f}")
        phase1_time = 0
        best_ordering_name = "Loaded from file"
    else:
        # First run k2
        print("\n" + "=" * 60)
        print("PHASE 1: K2 with Multiple Orderings")
        print("=" * 60)
        
        best_k2_score = -np.inf
        best_k2_G = None
        best_k2_graph_dict = None
        best_ordering_name = None
        
        phase1_start = time.time()
        
        orderings_to_try = []
        orderings_to_try.append(("Original", variables.copy()))
        orderings_to_try.append(("Reverse", variables[::-1]))
        
        for i in range(num_orderings - 2):
            random_ordering = variables.copy()
            np.random.shuffle(random_ordering)
            orderings_to_try.append((f"Random-{i+1}", random_ordering))
        
        for ordering_name, ordering in orderings_to_try:
            print(f"\n[{ordering_name}] Ordering: {ordering}")
            
            iter_start = time.time()
            G, graph_dict = k2_search(data, ordering, max_parents=max_parents)
            iter_end = time.time()
            iter_time = iter_end - iter_start
            
            score = bayesian_score(data, graph_dict)
            edges = G.number_of_edges()
            
            print(f"[{ordering_name}] Score: {score:.2f} | Edges: {edges} | Time: {iter_time:.2f}s", end="")
            
            if score > best_k2_score:
                best_k2_score = score
                best_k2_G = G
                best_k2_graph_dict = graph_dict
                best_ordering_name = ordering_name
                print(" ← NEW BEST!")
            else:
                print()
        
        phase1_end = time.time()
        phase1_time = phase1_end - phase1_start
        
        print("-" * 60)
        print(f"Phase 1 Complete | Best: {best_ordering_name} | Score: {best_k2_score:.2f} | Time: {phase1_time:.2f}s")
        print(f"Improvement from K2: {best_k2_score - initial_score:.2f}")
    
    # Then run simulated annealing

    print("\n" + "=" * 60)
    print("PHASE 2: Simulated Annealing Refinement")
    print("=" * 60)
    print(f"Starting from best K2 graph ({best_k2_G.number_of_edges()} edges)")
    print(f"Running simulated annealing with {k_max_sa} iterations...")
    print(f"Temperature: {initial_temp} | Cooling: {cooling}")
    
    phase2_start = time.time()
    final_G, final_graph_dict = simulated_annealing(data, best_k2_G, k_max=k_max_sa, initial_temp=initial_temp, cooling=cooling)
    phase2_end = time.time()
    phase2_time = phase2_end - phase2_start
    
    final_score = bayesian_score(data, final_graph_dict)
    
    print("-" * 60)
    print(f"Phase 2 Complete | Final Score: {final_score:.2f} | Time: {phase2_time:.2f}s")
    print(f"Improvement from simulated annealing: {final_score - best_k2_score:.2f}")
    
    
    total_time = phase1_time + phase2_time
    print("\n" + "=" * 60)
    print("FINAL SUMMARY")
    print("=" * 60)
    print(f"Initial score (empty graph): {initial_score:.2f}")
    print(f"After K2 (best of {num_orderings}): {best_k2_score:.2f} (+{best_k2_score - initial_score:.2f})")
    print(f"After simulated annealing: {final_score:.2f} (+{final_score - best_k2_score:.2f})")
    print(f"Total improvement: {final_score - initial_score:.2f}")
    print(f"Number of edges: {final_G.number_of_edges()}")
    print(f"⏱️  Total time: {total_time:.2f} seconds ({total_time/60:.2f} minutes)")
    print("=" * 60)
    
    print(f"\nWriting graph to {outfile}...")
    with open(outfile, 'w') as f:
        for edge in final_G.edges():
            f.write(f"{edge[0]},{edge[1]}\n")
    
    print("Done!")
    
    dataset_name = infile.split('/')[-1].replace('.csv', '')
    update_results_log('k2-multi-sa', dataset_name, final_score, final_G.number_of_edges(), total_time)
    
    return final_score, final_G

# TESTING
########################################################

def test_example():
    """Test that our scoring function works on the example"""
    print("Running test on example data...")
    data = pd.read_csv('example/example.csv')
    graph = load_graph('example/example.gph')
    score = bayesian_score(data, graph)
    expected = -132.57689402451837
    
    print(f"Computed Score: {score}")
    print(f"Expected Score: {expected}")
    print(f"Difference: {abs(score - expected)}")
    
    if abs(score - expected) < 0.001:
        print("✓ Test PASSED!")
    else:
        print("✗ Test FAILED!")
    
    return score


def main():
    # Test mode
    if len(sys.argv) == 2 and sys.argv[1] == 'test':
        test_example()
        return
    
    # Normal mode: structure learning with method choice
    if len(sys.argv) < 4:
        raise Exception("usage: python project1.py <method> <infile>.csv <outfile>.gph [params]\n"
                       "       python project1.py test\n"
                       "where <method> is:\n"
                       "  'k2' - K2 algorithm\n"
                       "  'random' - Random baseline\n"
                       "  'local' - Local search [k_max]\n"
                       "  'greedy' - Greedy hill climbing [k_max]\n"
                       "  'sa' or 'simulated-annealing' - Simulated annealing [k_max] [initial_temp] [cooling]\n"
                       "  'k2-multi' - K2 with multiple orderings [num_orderings]\n"
                       "  'k2-multi-local' - K2 multi + local search [num_orderings] [k_max] [initial_gph]\n"
                       "  'k2-multi-greedy' - K2 multi + greedy hill climbing [num_orderings] [k_max] [initial_gph]\n"
                       "  'k2-multi-sa' - K2 multi + simulated annealing [num_orderings] [k_max] [temp] [cooling] [initial_gph]")
    
    method = sys.argv[1]
    inputfilename = sys.argv[2]
    outputfilename = sys.argv[3]
    
    if method == 'k2':
        compute(inputfilename, outputfilename)
    elif method == 'random':
        compute_random_baseline(inputfilename, outputfilename)
    elif method == 'local':
        k_max = int(sys.argv[4]) if len(sys.argv) > 4 else 1000
        compute_local_search(inputfilename, outputfilename, k_max=k_max)
    elif method == 'greedy':
        k_max = int(sys.argv[4]) if len(sys.argv) > 4 else 1000
        compute_greedy_hill_climbing(inputfilename, outputfilename, k_max=k_max)
    elif method == 'sa' or method == 'simulated-annealing':
        k_max = int(sys.argv[4]) if len(sys.argv) > 4 else 1000
        initial_temp = float(sys.argv[5]) if len(sys.argv) > 5 else 100
        cooling = sys.argv[6] if len(sys.argv) > 6 else 'exponential'
        compute_simulated_annealing(inputfilename, outputfilename, k_max=k_max, initial_temp=initial_temp, cooling=cooling)
    elif method == 'k2-multi':
        num_orderings = int(sys.argv[4]) if len(sys.argv) > 4 else 5
        compute_k2_multiple_orderings(inputfilename, outputfilename, num_orderings=num_orderings)
    elif method == 'k2-multi-local':
        num_orderings = int(sys.argv[4]) if len(sys.argv) > 4 else 10
        k_max_local = int(sys.argv[5]) if len(sys.argv) > 5 else 5000
        initial_gph = sys.argv[6] if len(sys.argv) > 6 else None
        compute_k2_multi_plus_local(inputfilename, outputfilename, num_orderings=num_orderings, 
                                k_max_local=k_max_local, initial_gph=initial_gph)
    elif method == 'k2-multi-greedy':
        num_orderings = int(sys.argv[4]) if len(sys.argv) > 4 else 10
        k_max_greedy = int(sys.argv[5]) if len(sys.argv) > 5 else 1000
        initial_gph = sys.argv[6] if len(sys.argv) > 6 else None
        compute_k2_multi_plus_greedy(inputfilename, outputfilename, num_orderings=num_orderings, k_max_local=k_max_greedy, initial_gph=initial_gph)
    elif method == 'k2-multi-sa':
        num_orderings = int(sys.argv[4]) if len(sys.argv) > 4 else 10
        k_max_sa = int(sys.argv[5]) if len(sys.argv) > 5 else 5000
        initial_temp = float(sys.argv[6]) if len(sys.argv) > 6 else 200
        cooling = sys.argv[7] if len(sys.argv) > 7 else 'exponential'
        initial_gph = sys.argv[8] if len(sys.argv) > 8 else None
        compute_k2_multi_plus_annealing(inputfilename, outputfilename, num_orderings=num_orderings, 
                                   k_max_sa=k_max_sa, initial_temp=initial_temp, 
                                   cooling=cooling, initial_gph=initial_gph)
    else:
        raise Exception(f"Unknown method: {method}. Use 'k2', 'random', 'local', 'greedy', 'k2-multi', or 'k2-multi-local'")


if __name__ == '__main__':
    main()
