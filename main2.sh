# ---------------------50 seeds IM on uniform-p model---------------------
# Yelp
python InfluenceMaximization1.py --f 0 --ds 'yelp' --wt 'uniform' --st 'random' --sn 50 --b '[0]' --s 200
python InfluenceMaximization1.py --f 0 --ds 'yelp' --wt 'uniform' --st 'degree_discount' --sn 50 --b '[0]' --s 200
# lastFM
python InfluenceMaximization1.py --f 0 --ds 'lastfm' --wt 'uniform' --st 'random' --sn 50 --b '[0]' --s 500
python InfluenceMaximization1.py --f 0 --ds 'lastfm' --wt 'uniform' --st 'degree_discount' --sn 50 --b '[0]' --s 500
# industry
python InfluenceMaximization1.py --f 0 --ds 'industry' --wt 'uniform' --st 'random' --sn 50 --b '[0]' --s 200
python InfluenceMaximization1.py --f 0 --ds 'industry' --wt 'uniform' --st 'degree_discount' --sn 50 --b '[0]' --s 200


# -----------------1 seed propagation-----------------
# Yelp - uniform-p  
python degree_distribution_task1.py --f 0 --ds 'yelp' --wt 'uniform' --sr 'fixed' --p '[0.01]' --b '[0]' --n 41000
python degree_distribution_task1.py --f 0 --ds 'yelp' --wt 'uniform' --sr 'fixed' --p '[0.05]' --b '[0]' --n 41000
python degree_distribution_task1.py --f 0 --ds 'yelp' --wt 'uniform' --sr 'fixed' --p '[0.1]' --b '[0]' --n 41000
# Yelp - weighted in-degree
python degree_distribution_task1.py --f 0 --ds 'yelp' --wt 'weighted' --sr 'fixed' --p '[1]' --b '[0]' --n 41000
# Yelp - TDIC
python degree_distribution_task1.py --f 1 --ds 'yelp' --wt 'weighted' --sr 'fixed' --p '[1]' --b '[0.3]' --n 41000

# LastFM - uniform-p 1-seed propagation 
python degree_distribution_task1.py --f 0 --ds 'lastfm' --wt 'uniform' --sr 'fixed' --p '[0.01]' --b '[0]' --n 18000
python degree_distribution_task1.py --f 0 --ds 'lastfm' --wt 'uniform' --sr 'fixed' --p '[0.05]' --b '[0]' --n 18000
python degree_distribution_task1.py --f 0 --ds 'lastfm' --wt 'uniform' --sr 'fixed' --p '[0.1]' --b '[0]' --n 18000
# LastFM - weighted in-degree 1-seed propagation
python degree_distribution_task1.py --f 0 --ds 'lastfm' --wt 'weighted' --sr 'fixed' --p '[1]' --b '[0]' --n 18000
# LastFM - TDIC 1-seed propagation
python degree_distribution_task1.py --f 1 --ds 'lastfm' --wt 'weighted' --sr 'fixed' --p '[1]' --b '[0.1]' --n 18000


# industry - uniform-p  
python degree_distribution_task1.py --f 0 --ds 'industry' --wt 'uniform' --sr 'fixed' --p '[0.01]' --b '[0]' --n 4021
python degree_distribution_task1.py --f 0 --ds 'industry' --wt 'uniform' --sr 'fixed' --p '[0.05]' --b '[0]' --n 4021
python degree_distribution_task1.py --f 0 --ds 'industry' --wt 'uniform' --sr 'fixed' --p '[0.1]' --b '[0]' --n 4021
# industry - weighted in-degree
python degree_distribution_task1.py --f 0 --ds 'industry' --wt 'weighted' --sr 'fixed' --p '[1]' --b '[0]' --n 4021
# industry - TDIC
python degree_distribution_task1.py --f 1 --ds 'industry' --wt 'weighted' --sr 'fixed' --p '[1]' --b '[0.3]' --n 4021


# ---------------------1~50 seeds IM on TDIC model---------------------
# Figure 6
## Yelp
python InfluenceMaximization1.py --f 1 --ds 'yelp' --wt 'weighted' --st 'random' --sn 51 --b '[0.3]' --s 200
python InfluenceMaximization1.py --f 1 --ds 'yelp' --wt 'weighted' --st 'degree_discount' --sn 51 --b '[0.3]' --s 200
## lastFM
python InfluenceMaximization1.py --f 1 --ds 'lastfm' --wt 'weighted' --st 'random' --sn 51 --b '[0.1]' --s 500
python InfluenceMaximization1.py --f 1 --ds 'lastfm' --wt 'weighted' --st 'degree_discount' --sn 51 --b '[0.1]' --s 500
## Industry
python InfluenceMaximization1.py --f 1 --ds 'industry' --wt 'weighted' --st 'random' --sn 51 --b '[0.3]' --s 200
python InfluenceMaximization1.py --f 1 --ds 'industry' --wt 'weighted' --st 'degree_discount' --sn 51 --b '[0.3]' --s 200
