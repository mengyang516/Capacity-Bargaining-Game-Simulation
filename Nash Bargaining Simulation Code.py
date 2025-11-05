# -*- coding: utf-8 -*-
"""
Created on Sat Nov 11 16:17:19 2023

@author: Mengyang
"""

import pandas as pd
import numpy as np
import random
import itertools
import matplotlib.pyplot as plt
from scipy.optimize import fsolve
from scipy.optimize import fixed_point
from scipy.optimize import brute
from scipy.optimize import minimize
from scipy.optimize import differential_evolution
import statsmodels.api as sm
from scipy.optimize import shgo
from scipy.spatial.distance import euclidean

n=200 #Market size
j=2 #Firm numbers j
coin=0.1
alpha=0.5#Price sensitivity
beta=1 #Preference parameter with hospital non-price characteristics vector 
np.random.seed(5)
mu=0 #Mean
sd=1 #Standard deviation
sigma=0.01 #distributional scaler for the TIEV distribution within the utility
e=np.random.gumbel(mu,sd,(n,j)) #TIEV for heterogeneous consumer shock against different products
price_test=150 #Number draws for price grid search
capacity_test=15 #Number draws for capacity grid search
eta=0.5 #Bargaining parameter
tau=2.5 #Insurer's objective weight between consumer welfare and insurer profit
under_mc=np.array([10]*j) #Marginal cost for serving one additional patient
over_mc=2 #Penalty coefficient when quantity exceeds capacity
char=np.array([10,10]) #Hospital characteristics (treat it as quality for now)
u_0=8 #Outside option utility

def delta(p,char): #All characteristics for hospital including the price
    return char*beta-np.array(p)*alpha*coin

def u(p): #Consumer utility
    return delta(p,char)+sigma*e

def s(p): # Market share without considering an outside good
    s_val=[]
    delta_val=delta(p,char)
    delta_all=np.sum(np.exp(delta(p, char)))
    for i in range(j):
        s_val.append(np.exp(delta_val[i])/(np.exp(u_0)+delta_all))
    return np.array(s_val)


#Now characterizing the cost function. Note here firms have the same marginal cost
 #marginal cost coefficient if the firm does not exceed the capacity
#convex cost part coefficient if the firm exceeds the capacity (acts as a penalty to produce over capacity)

def q(p): #total quantity on the market
    return n*s(p)

def c(p,x): #total cost matrix
    return q(p)*under_mc+1/over_mc*np.exp(over_mc*(q(p)-x))

def mc(p,x): #marginal cost
    return under_mc+np.exp(over_mc*(q(p)-x))

def profit(p,x): #profit function
    return p*q(p)-c(p,x)


def mco_value(p,char): #Insurer objective
    return n*tau*(np.log(np.sum(np.exp(delta(p,char)))))/alpha-(1-coin)*np.sum(p*q(p))

def nash_product(p,x): #compute the nash bargaining product
    nash_prod=[]
    profit_val=profit(p,x)
    for i in range(j):
        if profit_val[i] >= 0:
            #Non-negativity for both hospital and insurer objectives, otherwise no contract
            mco_diff = mco_value(p,char) - mco_value(np.delete(p,i),np.delete(char,i))
            if mco_diff >= 0:
                nb_prod = (profit_val[i]**eta) * (mco_diff**(1-eta))
            else:
                nb_prod = 0
        else:
            nb_prod = 0
        nash_prod.append(nb_prod)
    return np.array(nash_prod)


def par_v_p(p): #FOCs of insurer objective wrt the price vector on the market
    share=s(p)
    par_val=[]
    for i in range(j):
        par_val.append(-tau*share[i]*coin*n-(1-coin)*n*share[i]-(1-coin)*alpha*coin*n*share[i]*(np.sum(p*share)-p[i]))
    return np.array(par_val)


def par_mc_p(p,x): #How firms' marginal cost change wrt demand
    return -over_mc*alpha*coin*n*s(p)*(1-s(p))*np.exp(over_mc*(q(p)-x))

def nb_foc(p,x): #FOCs for Nash bargaining
    foc_val=[]
    mc_val=mc(p,x)
    share=s(p)
    v_p_val=par_v_p(p)
    q_val=q(p)
    cost=c(p,x)
    for i in range(j):
        denominator = mco_value(p,char)-mco_value(np.delete(p,i),np.delete(char,i))
        # Prevent division by zero
        if abs(denominator) < 1e-8:
            omega_lambda_val = float('inf')
        else:
            omega_lambda_val = -n*coin*share[i]*(1-share[i])+(1-eta)/eta*v_p_val[i]/denominator
        
        if omega_lambda_val != 0:
            foc_val.append(p[i]-mc_val[i]+q_val[i]/omega_lambda_val-((1-eta)/eta*v_p_val[i]/denominator)/omega_lambda_val*(cost[i]/q_val[i]-mc_val[i]))
        else:
            foc_val.append(float('inf'))
    return np.array(foc_val)



def nb_obj(p,x): #Minimize the sum of squared residuals
    return np.sum(np.square(nb_foc(p,x)))


#Standard grid search setup
def x_allocation(test, j):
    x_new = np.linspace(1, 180, test)
    combinations = np.array(list(itertools.product(x_new, repeat=j)))
    return combinations

# price_range = np.linspace(0, np.max(char*beta)/(alpha*coin), price_test)  
price_range = np.linspace(0, np.max(char*beta)/(alpha*coin) , price_test)  
price_grid = [(p1, p2) for p1 in price_range for p2 in price_range]

x_arr=x_allocation(capacity_test,j)

def nb_solution(x):
    bounds = [(0, np.max(char*beta)/(alpha*coin)) for _ in range(j)]
    objective = lambda p: nb_obj(p, x)
    result = differential_evolution(objective, bounds)
    if result.success:
        return result.x  # Return the optimal price vector
    else:
        raise ValueError("Global optimization failed: " + result.message)


nb_solutions = np.array([nb_solution(x) for x in x_arr])

def compute_nash_matrices(nb_solutions, x_arr):
    nash_products = []
    profits = []
    quantities = []
    
    for i, x in enumerate(x_arr):
        optimal_price = nb_solutions[i]
        nash_prod = nash_product(optimal_price, x)
        profit_val = profit(optimal_price, x)
        quantity_val = q(optimal_price)
        
        nash_products.append(nash_prod)
        profits.append(profit_val)
        quantities.append(quantity_val)
    
    return np.array(nash_products), np.array(profits), np.array(quantities)

nash_products_matrix, profits_matrix, quantities_matrix = compute_nash_matrices(nb_solutions, x_arr)

df = pd.DataFrame({
    'Capacity_Firm_1': x_arr[:, 0],
    'Capacity_Firm_2': x_arr[:, 1],
    'Price_Firm_1': nb_solutions[:, 0],
    'Price_Firm_2': nb_solutions[:, 1],
    'Profit_Firm_1': profits_matrix[:, 0],
    'Profit_Firm_2': profits_matrix[:, 1],
    'Nash_Product_Firm_1': nash_products_matrix[:, 0],
    'Nash_Product_Firm_2': nash_products_matrix[:, 1],
    'Quantity_Firm_1': quantities_matrix[:, 0],
    'Quantity_Firm_2': quantities_matrix[:, 1]
})


df.loc[df['Nash_Product_Firm_1'] == 0, ['Profit_Firm_1', 'Quantity_Firm_1', 'Price_Firm_1']] = 0
df.loc[df['Nash_Product_Firm_2'] == 0, ['Profit_Firm_2', 'Quantity_Firm_2', 'Price_Firm_2']] = 0
df.loc[df['Nash_Product_Firm_1'] == 0, ['Price_Firm_1']] = 10000
df.loc[df['Nash_Product_Firm_2'] == 0, ['Price_Firm_2']] = 10000
# Compute the utility for each firm based on the prices and characteristics
df['Utility_Firm_1'] = delta(df['Price_Firm_1'], char[0])
df['Utility_Firm_2'] = delta(df['Price_Firm_2'], char[1])
df['nb_foc_Firm_1'], df['nb_foc_Firm_2'] = zip(*df.apply(lambda row: nb_foc([row['Price_Firm_1'], row['Price_Firm_2']], 
                                                                               [row['Capacity_Firm_1'], row['Capacity_Firm_2']]), axis=1))
df['nb_obj'] = df.apply(lambda row: nb_obj([row['Price_Firm_1'], row['Price_Firm_2']], 
                                            [row['Capacity_Firm_1'], row['Capacity_Firm_2']]), axis=1)
# Compute the total utility by multiplying the utility by the quantity and summing for both firms
df['Total_Utility'] = (df['Utility_Firm_1'] * df['Quantity_Firm_1']) + (df['Utility_Firm_2'] * df['Quantity_Firm_2'])
df['MCO_Valuation_Firm_1'] = np.where(df['Profit_Firm_1'] > 0,
                                       np.power(df['Nash_Product_Firm_1'] / 
                                                np.power(df['Profit_Firm_1'], eta), 1/(1-eta)),
                                       np.nan)

df['MCO_Valuation_Firm_2'] = np.where(df['Profit_Firm_2'] > 0,
                                       np.power(df['Nash_Product_Firm_2'] / 
                                                np.power(df['Profit_Firm_2'], eta), 1/(1-eta)),
                                       np.nan)

df['MCO_Total_Value'] = df.apply(lambda row: mco_value([row['Price_Firm_1'], row['Price_Firm_2']],char), axis=1)

#Function that generates contour plot
def create_contour_plot(df, x, y, z, title, file_name):
    # Convert the columns into a grid
    X, Y = np.meshgrid(df[x].unique(), df[y].unique())
    Z = df.pivot_table(index=x, columns=y, values=z).T.values
    fig, ax = plt.subplots(figsize=(6, 5))
    contour = ax.contourf(X, Y, Z, levels=50, cmap='viridis')
    plt.colorbar(contour, ax=ax)
    ax.set_title(title)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    

variables_to_plot = [
    ('Profit_Firm_1', 'profit_firm_1'),
    ('Price_Firm_1', 'price_firm_1'),
    ('MCO_Total_Value', 'mco_total_value'),
    ('Total_Utility', 'total_utility'),
    ('Quantity_Firm_1','quantity_firm_1')
]


for value_column, file_name in variables_to_plot:
    create_contour_plot(df, 'Capacity_Firm_1', 'Capacity_Firm_2', value_column, value_column.replace('_', ' '), file_name)


def find_max_profit_capacities(df):
    max_profit_capacity_firm_1 = []
    max_profit_capacity_firm_2 = []
    for capacity_firm_2 in df['Capacity_Firm_2'].unique():
        # Filter data for each capacity of Firm 2 and find the capacity of Firm 1 that maximizes profit
        subset = df[df['Capacity_Firm_2'] == capacity_firm_2]
        max_profit_row = subset.loc[subset['Profit_Firm_1'].idxmax()]
        max_profit_capacity_firm_1.append((max_profit_row['Capacity_Firm_1'], capacity_firm_2))
    for capacity_firm_1 in df['Capacity_Firm_1'].unique():
        # Filter data for each capacity of Firm 1 and find the capacity of Firm 2 that maximizes profit
        subset = df[df['Capacity_Firm_1'] == capacity_firm_1]
        max_profit_row = subset.loc[subset['Profit_Firm_2'].idxmax()]
        max_profit_capacity_firm_2.append((capacity_firm_1, max_profit_row['Capacity_Firm_2']))

    return np.array(max_profit_capacity_firm_1), np.array(max_profit_capacity_firm_2)

max_profit_capacity_firm_1, max_profit_capacity_firm_2 = find_max_profit_capacities(df)

def find_nearest_intersection(line1, line2):
    min_distance = float('inf')
    nearest_point = None
    for point1 in line1:
        for point2 in line2:
            distance = euclidean(point1, point2)
            if distance < min_distance:
                min_distance = distance
                nearest_point = (point1, point2)
    # Averaging the coordinates of the nearest points as an approximation of the intersection
    if nearest_point is not None:
        optimal_capacity_firm_1 = (nearest_point[0][0] + nearest_point[1][0]) / 2
        optimal_capacity_firm_2 = (nearest_point[0][1] + nearest_point[1][1]) / 2
        return optimal_capacity_firm_1, optimal_capacity_firm_2
    else:
        return None

# Find the intersection for the two profit-maximizing paths
optimal_capacity = find_nearest_intersection(max_profit_capacity_firm_1, max_profit_capacity_firm_2)

# Update the plot with the optimal capacity allocation
plt.figure(figsize=(10, 6))

# Plotting the lines for each firm
plt.plot(max_profit_capacity_firm_1[:, 0], max_profit_capacity_firm_1[:, 1], label='Profit Max for Firm 1 given Firm 2')
plt.plot(max_profit_capacity_firm_2[:, 0], max_profit_capacity_firm_2[:, 1], label='Profit Max for Firm 2 given Firm 1')

# Check if the optimal capacity allocation is found
if optimal_capacity is not None:
    plt.scatter(*optimal_capacity, color='red', label='Optimal Capacity Allocation')
    plt.annotate(f"Optimal ({optimal_capacity[0]:.2f}, {optimal_capacity[1]:.2f})", optimal_capacity)

plt.xlabel('Capacity Firm 1')
plt.ylabel('Capacity Firm 2')
plt.title('Profit Maximization Capacities of Two Firms with Optimal Allocation')
plt.legend()

plt.show()

