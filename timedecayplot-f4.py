# figure 4
import matplotlib.pyplot as plt

def fun1(filename):
    # Reading data from file1.dat
    x, y = [], []
    with open(filename, 'r') as file:
        for line in file:
            xi, yi = line.strip().split()
            x.append(float(xi))
            y.append(float(yi))
    return x, y

Yelp_random = 'yelp_TD0.3newbeta_weighted_50seed_random_500sim.dat'
Yelp_dd = 'yelp_giant_TD0.3newbeta_weighted_50seed_dd_500sim.dat'

# Step 1: Read the data from both .dat files
x1, y1 = fun1(Yelp_random)
x2, y2 = fun1(Yelp_dd)

# Step 2: Create the plot
plt.figure(figsize=(8, 6))
plt.plot(x1, y1, color='b', label='Random')
plt.plot(x2, y2, color='r', label='Optimized')

plt.xlabel('#seeds')
plt.ylabel('Influence Spread')
plt.title('Yelp')
plt.legend()

plt.savefig('Yelp_IM.pdf', dpi=600, bbox_inches='tight')
plt.close()



Lastfm_random = 'LASTFM_TD0.1newbeta_weighted_50seed_dd_500sim.dat'
Lastfm_dd = 'LASTFM_TD0.1newbeta_weighted_50seed_random_500sim.dat'

# Step 1: Read the data from both .dat files
x1, y1 = fun1(Lastfm_random)
x2, y2 = fun1(Lastfm_dd)

# Step 2: Create the plot
plt.figure(figsize=(8, 6))
plt.plot(x1, y1, color='b', label='Random')
plt.plot(x2, y2, color='r', label='Optimized')

plt.xlabel('#seeds')
plt.ylabel('Influence Spread')
plt.title('LastFM')
plt.legend()

plt.savefig('LastFM_IM.pdf', dpi=600, bbox_inches='tight')
plt.close()

Hept_random = 'hept_TD0.1newbeta_weighted_50seed_dd_500sim.dat'
Hept_dd = 'hept_TD0.1newbeta_weighted_50seed_random_500sim.dat'

# Step 1: Read the data from both .dat files
x1, y1 = fun1(Hept_random)
x2, y2 = fun1(Hept_dd)

# Step 2: Create the plot
plt.figure(figsize=(8, 6))
plt.plot(x1, y1, color='b', label='Random')
plt.plot(x2, y2, color='r', label='Optimized')

plt.xlabel('#seeds')
plt.ylabel('Influence Spread')
plt.title('HEPT')
plt.legend()

plt.savefig('HEPT_IM.pdf', dpi=600, bbox_inches='tight')
plt.close()

Xbox_random = 'hept_TD0.1newbeta_weighted_50seed_dd_500sim.dat'
Xbox_dd = 'hept_TD0.1newbeta_weighted_50seed_random_500sim.dat'

# Step 1: Read the data from both .dat files
x1, y1 = fun1(Hept_random)
x2, y2 = fun1(Hept_dd)

# Step 2: Create the plot
plt.figure(figsize=(8, 6))
plt.plot(x1, y1, color='b', label='Random')
plt.plot(x2, y2, color='r', label='Optimized')

plt.xlabel('#seeds')
plt.ylabel('Influence Spread')
plt.title('HEPT')
plt.legend()

plt.savefig('HEPT_IM.pdf', dpi=600, bbox_inches='tight')
plt.close()