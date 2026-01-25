# Comaprison between random and influence maximization
# Uniform weight
## Yelp
python InfluenceMaximization1-Uniform_IC.py --ds 'yelp' --wt 'uniform' --st 'degree_discount' --sn 50 --b '[0]' --s 200
python InfluenceMaximization1-Uniform_IC.py --ds 'yelp' --wt 'uniform' --st 'random' --sn 50 --b '[0]' --s 200
## lastFM
python InfluenceMaximization1-Uniform_IC.py --ds 'lastfm' --wt 'uniform' --st 'degree_discount' --sn 50 --b '[0]' --s 500
python InfluenceMaximization1-Uniform_IC.py --ds 'lastfm' --wt 'uniform' --st 'random' --sn 50 --b '[0]' --s 500
# Industry
python InfluenceMaximization1-Uniform_IC.py --ds 'industry' --wt 'uniform' --st 'degree_discount' --sn 50 --b '[0]' --s 200
python InfluenceMaximization1-Uniform_IC.py --ds 'industry' --wt 'uniform' --st 'random' --sn 50 --b '[0]' --s 200

# Uniform influence maximization
## Yelp
python Uniform-IC-1_seed.py --ds 'yelp' --wt 'weighted' --sr 'fixed' --p '[0.05]' --n 10000
## lastFM
python Uniform-IC-1_seed.py --ds 'lastfm' --wt 'weighted' --sr 'fixed' --p '[1]' --b '[0.01]' --n 1892
## Industry
python Uniform-IC-1_seed.py --ds 'industry' --wt 'weighted' --sr 'fixed' --p '[1]' --n 4021


# figure 4
python InfluenceMaximization1-Uniform_IC.py --ds 'industry' --wt 'weighted' --st 'degree_discount' --sn 50 --b '[0.3]' --s 500
python InfluenceMaximization1-Uniform_IC.py --ds 'industry' --wt 'weighted' --st 'random' --sn 50 --b '[0.3]' --s 500

python TDIC-1_seed.py --ds 'yelp' --wt 'weighted' --sr 'fixed' --p '[1]' --b '[0.01]' --n 10000
python TDIC-1_seed.py --ds 'lastfm' --wt 'weighted' --sr 'fixed' --p '[1]' --b '[0.01]' --n 1892
python TDIC-1_seed.py --ds 'industry' --wt 'weighted' --sr 'fixed' --p '[1]' --b '[0.3]' --n 4021

python Uniform-IC-1_seed.py --ds 'industry' --wt 'uniform' --sr 'fixed' --p '[0.01]' --n 4021
python Uniform-IC-1_seed.py --ds 'industry' --wt 'uniform' --sr 'fixed' --p '[0.05]' --n 4021
python Uniform-IC-1_seed.py --ds 'industry' --wt 'uniform' --sr 'fixed' --p '[0.1]' --n 4021