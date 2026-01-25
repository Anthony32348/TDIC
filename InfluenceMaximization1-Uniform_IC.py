from functools import partial
import multiprocessing

import argparse
import ast  # Safe evaluation of literals


import ndlib.models.ModelConfig
import ndlib.models.epidemics.IndependentCascadesModel
import networkx as nx
import numpy as np
import math
import random
import future.utils

N_RUNS = 1
N_CPU = multiprocessing.cpu_count()-2
N_seeds_range = 4
np.random.seed(4)


def load_graph(dataset='yelp'):
    if dataset == 'yelp':
        file_graph = './data/yelp/friends_giant.dat'
    elif dataset == 'hept':
        file_graph = './data/hept/hept_giant.txt'
    elif dataset == 'lastfm':
        file_graph = './data/lastFM/user_friends.dat'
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

def degreeDiscountIC(Graph, weights, N_seeds, p=.01):
    d = dict()
    dd = dict()
    t = dict()
    S = []
    for u in Graph:
        d[u] = 0
        dd[u] = 0
        t[u] = 0
    for edge in weights: 
        d[edge[0]] += weights[edge]
        d[edge[1]] += weights[edge]
        dd[edge[0]] += weights[edge]
        dd[edge[1]] += weights[edge]

    for i in range(N_seeds):
        u = max(dd, key=dd.get)
        dd.pop(u)
        S.append(u)
        for v in Graph[u]:
            if v not in S:
                t[v] += weights[(u, v)] if (u, v) in weights else weights[(v, u)]
                dd[v] = d[v] - 2 * t[v] - (d[v] - t[v]) * t[v] * p
    return S


def get_seeds(graph, weights, seed_type='random', seed_num=50, parameter=0.5):
    S = []
    if seed_type == 'random':
        node_list = []
        for node in graph.nodes():
            node_list.append(str(node))
        for i in range(seed_num):
            a = random.choice(node_list)
            S.append(a)
            node_list.remove(a)
    elif seed_type == 'degree_discount':
        S = degreeDiscountIC(graph, weights, seed_num, parameter)
    
    return S


def get_config_with_seed_set(graph, weights, seed_set, parameter=1):
    config = ndlib.models.ModelConfig.Configuration()

    for e in graph.edges():
        weight = weights[e]
        config.add_edge_configuration('threshold', e, parameter * weight)

    config.add_model_initial_configuration('Infected', seed_set)

    return config

def run_single_decay_IC_new(graph, config, beta=None, history=False):
    model = ndlib.models.epidemics.IndependentCascadesModel(graph)
    model.set_initial_status(config)
    if history:
        user_time = {}
    beta_num = beta[0]

    while True:
        iteration = model.iteration()
        
        for e in graph.edges():
            old_weight = config.get_edges_configuration()['threshold'][e]
            new_weight = old_weight * math.exp(-beta_num) if old_weight * math.exp(
                -beta_num) <= 1 else 1
            config.add_edge_configuration('threshold', e, new_weight)
        
        edges_cfg = config.get_edges_configuration()
        for param, edge_to_values in future.utils.iteritems(edges_cfg):
            for e in edge_to_values:
                model.params['edges'][param][e] = edge_to_values[e]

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

def run_config_IC_decay_with_seed(graph, weights,beta, parameter):
    results_dict = {}
    config = get_config_with_seed_set(graph, weights, parameter['seed_set'], parameter['parameter'])
    np.random.seed(parameter['seed'])
    result, user_time = run_single_decay_IC_new(graph, config, beta, history=True)
    results_dict['result'] = result
    results_dict['user_time'] = user_time
    results_dict['parameter'] = parameter['parameter']

    return results_dict

def get_influence_spread(cascade_results, parameters, simulation_times):
    influence_spread = {}
    for parameter in parameters:
        influence_spread[parameter] = 0
    for cascade_result in cascade_results:
        influence_spread[cascade_result['parameter']] += cascade_result['result'][2]

    return influence_spread


def run_IC_decay_IM_task_parallel(dataset='yelp', weight_type='random', seed_type='random', seed_num=50, beta=None, parameters=None, simulation_times=1000):
    print("the model is IC with uniform p and time decay")
    print("seed select method:" + seed_type)
    print("seed number:" + str(seed_num))

    graph = load_graph(dataset)
    print("total node number of graph:" + str(graph.number_of_nodes()))

    weights = get_weights(graph, weight_type)

    pool_parameters = []
    for i in range(0, simulation_times):
        for parameter in parameters:
            pool_parameter = {}
            pool_parameter['parameter'] = parameter
            pool_parameter['seed_set'] = get_seeds(graph,weights,seed_type,seed_num,parameter)
            pool_parameter['seed'] = np.random.randint(0, 999999)
            pool_parameters.append(pool_parameter)
    pool = multiprocessing.Pool(N_CPU)

    config_IC_part = partial(run_config_IC_decay_with_seed, graph, weights, beta)
    cascade_results = pool.map(config_IC_part, pool_parameters)
    print("finish cascade!")

    parameters_spread = get_influence_spread(cascade_results,parameters,simulation_times)
    parameters_spread = sorted(parameters_spread.items(),key = lambda x:x[0])

    f_out = open(f'./{dataset}_beta_{beta[0]}_weighted_{weight_type}_seedtype_{seed_type}_{simulation_times}_sim.dat', 'w')
    for parameter in parameters_spread:
        tmp_spread = parameter[1]/simulation_times
        f_out.write(str(parameter[0]) +' '+ str(tmp_spread)+'\n')
    f_out.close()


def parse_list(s):
    return ast.literal_eval(s)

def main():
    p = [x/100 for x in range(0,101,1)]        # global
    # p = [x/100 for x in range(0, 121, 2)]    # local

    parser = argparse.ArgumentParser()
    parser.add_argument('--ds', type=str, help='dataset')
    parser.add_argument('--wt', type=str, help='weight_type')
    parser.add_argument('--st', type=str, help='seed_type')
    parser.add_argument('--sn', type=int, help='seed_num')
    parser.add_argument('--b', type=parse_list, help='List of betas')
    
    parser.add_argument('--s', type=int, help='simulation_times')
    args = parser.parse_args()

    # Use parsed arguments
    run_IC_decay_IM_task_parallel(dataset=args.ds, weight_type=args.wt, seed_type=args.st, seed_num=args.sn, beta=args.b, parameters=p, simulation_times=args.s)

if __name__ == "__main__":
    main()

# python InfluenceMaximization1-Uniform_IC.py --ds 'hept' --wt 'uniform' --st 'degree_discount' --sn 50 --b '[0]' --s 200
# python InfluenceMaximization1-Uniform_IC.py --ds 'hept' --wt 'uniform' --st 'random' --sn 50 --b '[0]' --s 200

# python InfluenceMaximization1-Uniform_IC.py --ds 'lastfm' --wt 'uniform' --st 'degree_discount' --sn 50 --b '[0]' --s 500
# python InfluenceMaximization1-Uniform_IC.py --ds 'lastfm' --wt 'uniform' --st 'random' --sn 50 --b '[0]' --s 500

# python InfluenceMaximization1-Uniform_IC.py --ds 'yelp' --wt 'uniform' --st 'degree_discount' --sn 50 --b '[0]' --s 200
# python InfluenceMaximization1-Uniform_IC.py --ds 'yelp' --wt 'uniform' --st 'random' --sn 50 --b '[0]' --s 200