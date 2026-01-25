# Table 1
import networkx as nx

def get_graph_arrtibute(dataset='yelp'):
    if dataset == 'yelp':
        file_graph = './data/yelp/friends_giant.dat'
    elif dataset == 'hept':
        file_graph = './data/hept/hept_giant.txt'
    elif dataset =='lastfm':
        file_graph = './data/lastFM/user_friends.dat'
    elif dataset == 'xbox':
        file_graph = '/home/v-yitiahuang/xbox_social_network/user_user_network.dat'
    print("get dataset:" + dataset)
    graph = nx.read_edgelist(file_graph)
    
    print("here are graph's number of nodes, number of edges, avg degree of nodes, max degree, and density")
    print(graph.number_of_nodes())
    print(graph.number_of_edges())
    avg_degree = 0
    max_degree = -1
    for i in nx.degree(graph):
        avg_degree += i[1]
        if i[1] > max_degree:
            max_degree = i[1]
    avg_degree = avg_degree/graph.number_of_nodes()
    print(avg_degree)
    print(max_degree)
    print(nx.density(graph))

    outputfile=f'socialnetwork_{dataset}.dat'
    with open(outputfile, 'w') as f_out:
        f_out.write('dataset: '+ dataset + '\n')
        f_out.write('number of nodes: '+ str(graph.number_of_nodes()) + '\n')
        f_out.write('number of edges: '+ str(graph.number_of_edges()) + '\n')
        f_out.write('avg degree of nodes: '+ str(avg_degree) + '\n')
        f_out.write('max degree: '+ str(max_degree) + '\n')
        f_out.write('density: '+ str(nx.density(graph)) + '\n')
        
    return

if __name__ == "__main__":
    get_graph_arrtibute('xbox')

# get_graph_arrtibute('yelp')
# get_graph_arrtibute('lastfm')
# get_graph_arrtibute('hept')
# get_graph_arrtibute('xbox')