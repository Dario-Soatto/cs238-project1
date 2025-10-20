import sys
import networkx as nx

def load_graph(gph_file, data_file):
    import pandas as pd
    
    data = pd.read_csv(data_file)
    variables = list(data.columns)
    
    G = nx.DiGraph()
    G.add_nodes_from(variables)
    
    with open(gph_file, 'r') as f:
        for line in f:
            if line.strip():
                parent, child = line.strip().split(',')
                G.add_edge(parent.strip(), child.strip())
    
    return G

def save_dot(G, dot_file):
    nx.drawing.nx_pydot.write_dot(G, dot_file)
    print(f"DOT file saved to {dot_file}")

if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: python graph_to_dot.py <graph.gph> <data.csv> <output.dot>")
        sys.exit(1)
    
    G = load_graph(sys.argv[1], sys.argv[2])
    save_dot(G, sys.argv[3])
