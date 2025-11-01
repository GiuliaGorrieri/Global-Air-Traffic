import os
import networkx as nx
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.backends.backend_pdf as pdf_backend
import numpy as np
import random
import plotly.graph_objects as go

AIRPORTS_FILE = "airports.dat"
ROUTES_FILE = "routes.dat"

def load_data(): 
    # Checking if the required files exist
    if not os.path.exists(AIRPORTS_FILE) or not os.path.exists(ROUTES_FILE):
        raise FileNotFoundError("File not found. Please check 'airports.dat' and 'routes.dat'.")
    
    # Loading airport data from 'airports.dat'
    airports_df = pd.read_csv("airports.dat", header=None, names=["AirportID", "Name", "City", "Country", 
        "IATA", "ICAO","Latitude", "Longitude", "Altitude", "Timezone", "DST","TzDatabaseTimeZone", "Type", "Source"])

    # Loading route data from 'routes.dat'
    routes_df = pd.read_csv("routes.dat", header=None, names=["Airline", "AirlineID", "SourceAirport", "SourceAirportID",
        "DestinationAirport", "DestinationAirportID", "Codeshare",
        "Stops", "Equipment"])

    # Filtering out rows where the source or destination airport ID is missing
    routes_df = routes_df[(routes_df["SourceAirportID"] != '\\N') & (routes_df["DestinationAirportID"] != '\\N')]

    # Converting SourceAirportID and DestinationAirportID to integers
    routes_df["SourceAirportID"] = routes_df["SourceAirportID"].astype(int)
    routes_df["DestinationAirportID"] = routes_df["DestinationAirportID"].astype(int)
    return airports_df, routes_df

def build_graph(airports_df, routes_df):
    # Creating a directed graph
    G = nx.DiGraph()

    # Adding nodes (airports) to the graph
    for index, row in airports_df.iterrows():
        G.add_node(int(row["AirportID"]), name=row["Name"], country=row["Country"], IATA=row["IATA"], ICAO=row["ICAO"], lat=row["Latitude"], lon=row["Longitude"])

    # Adding edges (routes) to the graph
    for index, row in routes_df.iterrows():
        G.add_edge(int(row["SourceAirportID"]), int(row["DestinationAirportID"]))
    return G

# Simulating node removal (either random or targeted) to assess network robustness
def simulate_removal(G, strategy='random', fraction_step=0.02):
    G_copy = G.copy()
    removed = []
    fractions = []
    largest_cc_sizes = []

    N = G_copy.number_of_nodes()

    # Deciding the removal order
    if strategy == 'targeted':
        node_list = sorted(G_copy, key=lambda n: G_copy.degree(n), reverse=True)
    else:
        node_list = list(G_copy.nodes())
        random.shuffle(node_list)

    step = int(fraction_step * N)
    for i in range(0, len(node_list), step):
        nodes_to_remove = node_list[i:i + step]
        G_copy.remove_nodes_from(nodes_to_remove)

        removed.extend(nodes_to_remove)

        if len(G_copy) > 0:
            largest_cc = max(nx.connected_components(G_copy), key=len)
            largest_cc_size = len(largest_cc) / N
        else:
            largest_cc_size = 0

        fractions.append(len(removed) / N)
        largest_cc_sizes.append(largest_cc_size)

    return fractions, largest_cc_sizes

# Plotting robustness curve comparing random vs targeted removal
def plot_robustness(G):
    G_undirected = G.to_undirected()
    N = G_undirected.number_of_nodes()

    frac_random, size_random = simulate_removal(G_undirected, strategy='random')
    frac_targeted, size_targeted = simulate_removal(G_undirected, strategy='targeted')

    plt.figure(figsize=(10,6))
    plt.plot(frac_random, size_random, label='Random Removal', marker='o')
    plt.plot(frac_targeted, size_targeted, label='Targeted Removal (hub)', marker='x')
    plt.xlabel('Fraction of Removed Nodes')
    plt.ylabel('Relative Size of the Largest Component')
    plt.title('Air Traffic Network Robustness')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

# Plotting the airport network on a world map using Plotly
def plot_map(G):
    nodes_with_coords = [n for n in G.nodes() if 'lat' in G.nodes[n] and 'lon' in G.nodes[n]]
    lats = [G.nodes[n]['lat'] for n in nodes_with_coords]
    lons = [G.nodes[n]['lon'] for n in nodes_with_coords]
    texts = [G.nodes[n]['name'] for n in nodes_with_coords]

    fig = go.Figure()

    # Plotting nodes (airports)
    fig.add_trace(go.Scattergeo(
        lon=lons,
        lat=lats,
        text=texts,
        mode='markers',
        marker=dict(size=3, color='blue'),
        name='Airports'))

    # Plotting edges (routes)
    for u, v in G.edges():
        if 'lat' in G.nodes[u] and 'lon' in G.nodes[u] and 'lat' in G.nodes[v] and 'lon' in G.nodes[v]:
            fig.add_trace(go.Scattergeo(
                lon=[G.nodes[u]['lon'], G.nodes[v]['lon']],
                lat=[G.nodes[u]['lat'], G.nodes[v]['lat']],
                mode='lines',
                line=dict(width=0.5, color='red'),
                opacity=0.3,
                showlegend=False))

    # Map settings
    fig.update_layout(title='Global Air Traffic Network',
        showlegend=True, 
        geo=dict(projection_type='natural earth',
            showland=True,
            landcolor='rgb(217, 217, 217)',
            showcountries=True,
            countrycolor="rgb(204, 204, 204)",))

    fig.write_html("rete_aeroporti.html")

# Getting top n centrality entries sorted by descending value
def top_n(metric_dict, n=10):
    items = list(metric_dict.items())
    items.sort(key=lambda x: x[1], reverse=True)
    return items[:n]

# Printing top 10 airports by a given metric
def print_top_centralities(title, centrality_dict, airport_info, iata_info, country_info):
    print("\nTop 10 Airports by " + title + "\n")
    for node, value in top_n(centrality_dict):
        name = airport_info.get(node, "Unknown")
        iata = iata_info.get(node, "")
        country = country_info.get(node, "")
        print("{} ({}, {}): {:.4f}".format(name, iata, country, value))

def plot_degree_distribution(G):
    # Calculating the degree of each node
    degrees = [G.degree(n) for n in G.nodes()]

    # Plotting a histogram of airport degrees (number of connections per airport)
    plt.figure(figsize=(12, 6))
    sns.set(style="whitegrid")

    plt.hist(degrees, bins=range(1, max(degrees)+1), color='skyblue', edgecolor='black', log=True)

    plt.title("Histogram of Node Degrees (log scale)")
    plt.xlabel("Degree")
    plt.ylabel("Number of Airports")
    plt.grid(True, axis='y', linestyle='-', alpha=0.6)
    plt.tight_layout()
    plt.show()

def compute_centralities(G):
    # Calculating centralities
    degree_dict = dict(G.degree())
    betweenness = nx.betweenness_centrality(G, normalized=True)
    closeness = nx.closeness_centrality(G)

    # Extracting the largest strongly connected component
    largest_cc = max(nx.strongly_connected_components(G), key=len)
    G_sub = G.subgraph(largest_cc)

    # Calculating eigenvector centrality only on the strongly connected component
    eigenvector_partial = nx.eigenvector_centrality_numpy(G_sub)

    # Filling the eigenvector dictionary for all nodes: 0 for nodes not in the largest component
    eigenvector = {} 
    for node in G.nodes():
        eigenvector[node] = eigenvector_partial.get(node, 0.0)
    
    return degree_dict, betweenness, closeness, eigenvector

# Creating a Dataframe with all centralities and airport info
def build_centrality_df(G, degree_dict, betweenness, closeness, eigenvector):
    airport_info = nx.get_node_attributes(G, 'name')
    country_info = nx.get_node_attributes(G, 'country')
    iata_info = nx.get_node_attributes(G, 'IATA')

    df = pd.DataFrame({
    'AirportID': list(G.nodes()),
    'Name': [airport_info.get(n, "") for n in G.nodes()],
    'Country': [country_info.get(n, "") for n in G.nodes()],
    'IATA': [iata_info.get(n, "") for n in G.nodes()],
    'Degree': [degree_dict.get(n, 0) for n in G.nodes()],
    'Betweenness': [betweenness.get(n, 0) for n in G.nodes()],
    'Closeness': [closeness.get(n, 0) for n in G.nodes()],
    'Eigenvector': [eigenvector.get(n, 0) for n in G.nodes()]})

    return df[["AirportID", "IATA", "Name", "Country", "Degree", "Betweenness", "Closeness", "Eigenvector"]]

# Function used to save: top airports into a PDF file and top airports for individual metrics
def save_table_pdf(df, metric, filename, top_n=30):
    df_metric = df[["AirportID", "IATA", "Name", "Country", metric]].sort_values(by=metric, ascending=False)
    pdf = pdf_backend.PdfPages(filename)
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.axis('tight')
    ax.axis('off')
    table = ax.table(
        cellText=df_metric.head(top_n).values,
        colLabels=df_metric.columns,
        cellLoc='center',
        loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.auto_set_column_width(col=list(range(len(df_metric.columns))))
    pdf.savefig(fig, bbox_inches='tight')
    pdf.close()
    plt.close(fig)

def graph_stats(G, name):
    degrees = [d for n, d in G.degree()]
    clustering = nx.average_clustering(G)

    try:
        # Calculating the diameter on the largest connected component only
        largest_cc = max(nx.connected_components(G), key=len)
        G_lcc = G.subgraph(largest_cc)
        diameter = nx.diameter(G_lcc)
    except:
        # If it fails (disconnected graph): NA
        diameter = "NA"  

    return {"Name": name,
        "Nodes": G.number_of_nodes(),
        "Edges": G.number_of_edges(),
        "Average Degree": np.mean(degrees),
        "Clustering": clustering,
        "Diameter": diameter}

def save_df_as_pdf(df, filename='output.pdf'):
    fig, ax = plt.subplots(figsize=(12, len(df)*0.5 + 1))
    ax.axis('off')

    table = ax.table(cellText=df.values,
                     colLabels=df.columns,
                     cellLoc='center',
                     loc='center')

    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.auto_set_column_width(col=list(range(len(df.columns))))

    plt.tight_layout()
    plt.savefig(filename, bbox_inches='tight')
    plt.close()

def build_and_compare_models(G):
    print("Building theoretical models")
    # Converting to undirected for theoretical model comparison
    G_real = G.to_undirected()
    N = G_real.number_of_nodes()
    M = G_real.number_of_edges()
    avg_degree = 2 * M / N
    print("Real network: N=" + str(N) + ", M=" + str(M) + ", average degree=" + str(round(avg_degree, 2)))

    # Building theoretical models
    N_sample = 1000
    p = avg_degree / (N_sample - 1)

    print("Starting to build ER (Random) model")
    G_er = nx.erdos_renyi_graph(N_sample, p)

    K = int(round(avg_degree))
    if K % 2 != 0:
        K = K + 1
    beta = 0.1

    print("Starting to build WS (Small-World) model")
    G_ws = nx.watts_strogatz_graph(N_sample, K, beta)

    m = max(1, int(round(avg_degree / 2)))

    print("Starting to build BA (Scale-Free) model")
    G_ba = nx.barabasi_albert_graph(N_sample, m)

    models = {"Real Network": G_real,
        "ER (Random)": G_er,
        "WS (Small-World)": G_ws,
        "BA (Scale-Free)": G_ba}

    # Calculating stats for each network
    rows = [graph_stats(Gm, name) for name, Gm in models.items()]
    df_stats = pd.DataFrame(rows)

    print("Starting comparison between real network and theoretical models:")
    print(df_stats)
    save_df_as_pdf(df_stats, 'stats_comparison.pdf')

    # Plot degree distributions in log-log scale
    plt.figure(figsize=(10, 6))
    sns.set(style="whitegrid")

    for name, Gm in models.items():
        degrees = [d for n, d in Gm.degree()]
        values, counts = np.unique(degrees, return_counts=True)
        plt.plot(values, counts, label=name, marker='o', linestyle='-')

    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Degree (k)", fontsize=12)
    plt.ylabel("Frequency", fontsize=12)
    plt.title("Degree Distribution (log-log)", fontsize=14)
    plt.legend()
    plt.grid(True, which="both", linestyle="--", linewidth=0.5)
    plt.tight_layout()
    plt.show()

def main():
    print("Program started successfully!")
    airports_df, routes_df = load_data()
    G = build_graph(airports_df, routes_df)

    print("Number of nodes (airports):" + str(G.number_of_nodes()))
    print("Number of edges (routes):" + str(G.number_of_edges()))

    plot_degree_distribution(G)

    degree_dict, betweenness, closeness, eigenvector = compute_centralities(G)

    airport_info = nx.get_node_attributes(G, 'name')
    iata_info = nx.get_node_attributes(G, 'IATA')
    country_info = nx.get_node_attributes(G, 'country')

    print_top_centralities("Degree", degree_dict, airport_info, iata_info, country_info)
    print_top_centralities("Betweenness", betweenness, airport_info, iata_info, country_info)
    print_top_centralities("Closeness", closeness, airport_info, iata_info, country_info)
    print_top_centralities("Eigenvector", eigenvector, airport_info, iata_info, country_info)

    centrality_df = build_centrality_df(G, degree_dict, betweenness, closeness, eigenvector)
    centrality_df_sorted = centrality_df.sort_values(by="Degree", ascending=False)
    
    save_table_pdf(centrality_df_sorted, "Degree", "Airports_Centralities.pdf", top_n=30)
    save_table_pdf(centrality_df_sorted, "Betweenness", "Airport_Betweenness.pdf", top_n=30)
    save_table_pdf(centrality_df_sorted, "Closeness", "Airports_Closeness.pdf", top_n=30)
    save_table_pdf(centrality_df_sorted, "Eigenvector", "Airports_Eigenvector.pdf", top_n=30)

    # PLotting network robustness
    plot_robustness(G)

    # Plotting geographic map
    plot_map(G)

    # Confronting the real network with theoretical models
    build_and_compare_models(G)

if __name__ == "__main__":
    main()
