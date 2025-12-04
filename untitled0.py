import numpy as np
from scipy.optimize import fsolve

# Given values
K_r = 5  # MHz (known value for Kr)
g = 17  # MHz (given g value)

# Function for solving K_f from the equation
def equation(K_f):
    term1 = 0.5 * K_f
    term2 = 0.5 * np.sqrt(-48 * g**2 + K_f**2 - 16 * g**2 + 0.5 * (16 * g**2 - K_f**2 + 48 * g)**2 + 16 * K_f**2 * g**2)
    return term1 - term2 - K_r  # Equation = 0 for fsolve

# Initial guess for K_f
initial_guess = 300  # MHz

# Solve for K_f using fsolve
K_f_solution = fsolve(equation, initial_guess)

# Extract the solution
K_f_solution = K_f_solution[0]

# Output the result
print(f'Solved K_f: {K_f_solution} MHz')

# Checking if the solution converged correctly (using multiple guesses)
initial_guesses = [5, 10, 30, 50, 100, 300, 500]  # Multiple initial guesses
solutions = []

for guess in initial_guesses:
    K_f_solution = fsolve(equation, guess)
    solutions.append(K_f_solution[0])

# Print all solutions found with different initial guesses
print("Solutions for K_f with different initial guesses:", solutions)
