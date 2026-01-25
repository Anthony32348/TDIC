from functools import partial
import multiprocessing
import argparse
import ast  # Safe evaluation of literals

import ndlib.models.ModelConfig
import ndlib.models.epidemics.IndependentCascadesModel
import networkx as nx
import numpy as np
import time

from scipy.stats import spearmanr

N_RUNS = 1
N_CPU = multiprocessing.cpu_count() - 2
N_seeds = 1
N_seeds_range = 4

np.random.seed(4)

def load_graph(dataset='yelp'):
    if dataset == 'yelp':
        file_graph = './data/yelp/friends_giant.dat'
    elif dataset == 'hept':
        file_graph = '../data/hept/hept_giant.txt'
    elif dataset =='lastfm':
        file_graph = '../data/lastFM/user_friends.dat'
    elif dataset == 'industry':
        file_graph = './data/industry/user_user_network.dat'
    print("get dataset:" + dataset)
    graph = nx.read_edgelist(file_graph)

    return graph

def get_weights(graph, weight_type='random'):
    weights = {}
    if weight_type == 'uniform':
        for edge in graph.edges():
            weights[edge] = 1
    elif weight_type == 'random':
        for edge in graph.edges():
            weights[edge] = np.random.random()
    elif weight_type == 'weighted':
        for edge in graph.edges():
            weights[edge] = 1 / graph.degree(edge[1])

    return weights

def get_config(graph, weights,seed_range, parameter=1 ):
    config = ndlib.models.ModelConfig.Configuration()
    if seed_range =='fixed':
        fraction_infected = N_seeds / len(graph.nodes)
        config.add_model_parameter('fraction_infected', fraction_infected)
    elif seed_range == 'range':
        seeds_num = np.random.randint(1, N_seeds_range)
        fraction_infected = seeds_num / len(graph.nodes)
    config.add_model_parameter('fraction_infected', fraction_infected)
    for e in graph.edges():
        weight = weights[e]
        config.add_edge_configuration('threshold', e, parameter * weight)

    return config


def get_user_item(cascade_results, parameters, graph):
    users_time = {}
    for parameter in parameters:
        users_time[parameter] = []
    for cascade_result in cascade_results:
        users_time[cascade_result['parameter']].append(cascade_result['user_time'])

    item = 0
    user_item = {}
    for user in graph.nodes:
        user_item[user] = {}
    for parameter in parameters:
        for user_times in users_time[parameter]:
            item += 1
            for user in user_times.keys():
                # print(user_item)
                user_item[str(user)][str(item)] = user_times[user]

    return user_item

def get_item_degree(user_item):
    item_degree = {}
    for user in user_item.keys():
        for item in user_item[user]:
            if item in item_degree.keys():
                item_degree[item] += 1
            else:
                item_degree[item] = 1
    return item_degree

def write_item_degree(parameters, item_degree, input_file):
    with open(input_file, 'w') as f_out:

        for parameter in parameters:
            f_out.write(str(parameter) + ' ')
        f_out.write('\n')
        for item in item_degree:
            f_out.write(str(item_degree[item]) + '\n')

def run_single_IC(graph, config, history=False, flag=1):
    model = ndlib.models.epidemics.IndependentCascadesModel(graph)
    model.set_initial_status(config)

    if history:
        user_time = {}

    while True:
        iteration = model.iteration()
        
        if history:
            for node in iteration['status']:
                if iteration['status'][node] == 1:
                    user_time[node] = iteration['iteration']

        if iteration['node_count'][1] == 0:
            break
   
    if history:
        return iteration['node_count'], user_time
    else:
        return iteration['node_count']


def run_config_IC(graph, weights, seed_range,parameter):

    results_dict = {}
    config = get_config(graph, weights,seed_range, parameter['parameter'])
    np.random.seed(parameter['seed'])
    result, user_time = run_single_IC(graph, config, history=True)
    results_dict['result'] = result
    results_dict['user_time'] = user_time
    results_dict['parameter'] = parameter['parameter']
    return results_dict


def run_IC_uniform(dataset='yelp', weight_type='uniform', seed_range ='fixed',parameters=None, N_items=1000):

    print("CPU_NUM:" + str(N_CPU))
    print("items number:" + str(N_items))
    print("parameters:")
    print(parameters)
    print("Here is the degree distribution task with unifrom P")
    if seed_range =='fixed':
        print("Initial seed number is fixed in "+ str(N_seeds))
    elif seed_range =='range':
        print("Initial seed number is random range in " + str(N_seeds_range))
    pool_parameters = []
    for i in range(0, N_items):
        for parameter in parameters:
            pool_parameter = {}
            pool_parameter['parameter'] = parameter
            pool_parameter['seed'] = np.random.randint(0, 999999)
            pool_parameters.append(pool_parameter)
    graph = load_graph(dataset)
    pool = multiprocessing.Pool(N_CPU)

    user_item = {}
    for user in graph.nodes:
        user_item[user] = {}

    weights = get_weights(graph, weight_type)

    start = time.time()

    config_IC_part = partial(run_config_IC, graph, weights,seed_range)
    cascade_results = pool.map(config_IC_part, pool_parameters)
    pool.close()
    pool.join()
    elapsed = (time.time() - start)
    print("Cascade Time used:", elapsed)
    print("cascades done")

    user_item = get_user_item(cascade_results, set(parameters), graph)
    item_degree = get_item_degree(user_item)
    write_item_degree(parameters, item_degree, f'./{weight_type}_P_{parameters[0]}_{dataset}_artificial_item_degree.dat')

def parse_list(s):
    return ast.literal_eval(s)  # Converts "[1,2,3]" → [1, 2, 3]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ds', type=str, help='dataset')
    parser.add_argument('--wt', type=str, help='weight_type')
    parser.add_argument('--sr', type=str, help='seed_range')

    parser.add_argument('--p', type=parse_list, help='List of parameters')
    parser.add_argument('--n', type=int, help='Number of items')
    args = parser.parse_args()

    # Use parsed arguments
    run_IC_uniform(dataset=args.ds, weight_type=args.wt, seed_range=args.sr, parameters=args.p, N_items=args.n)

if __name__ == "__main__":
    main()

