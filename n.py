import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 1. Define the function and its derivatives
def f(x):
    """Function: f(x) = x^3 - 8x + 5"""
    return x**3 - 8*x + 5

def df(x):
    """First Derivative: f'(x) = 3x^2 - 8"""
    return 3*x**2 - 8

def newton_raphson(x0, tol=1e-5, max_iter=100):
    """
    Apply the Newton-Raphson method to find a root.

    :param x0: Initial approximation.
    :param tol: Tolerance (maximum error |x_{i+1} - x_i|).
    :param max_iter: Maximum number of iterations.
    :return: DataFrame with results and the approximate root.
    """
    
    # List to store results for the table
    results = []
    x_i = x0
    
    # Start the iterative process
    for i in range(max_iter):
        
        # Calculate function and derivative values
        f_x = f(x_i)
        df_x = df(x_i)
        
        # Check for division by zero
        if abs(df_x) < 1e-10:
            print("❗ Error: Derivative is zero. Cannot proceed.")
            return pd.DataFrame(results, columns=['i', 'x_i', 'Error']), x_i

        # Calculate the next approximation: x_{i+1} = x_i - f(x_i) / f'(x_i)
        x_next = x_i - (f_x / df_x)
        
        # Calculate the absolute error: |x_{i+1} - x_i|
        error = abs(x_next - x_i)
        
        # Add results to the list
        if i == 0:
            results.append([i, round(x_i, 9), np.nan])
        
        results.append([i+1, round(x_next, 9), round(error, 9)])
        
        # Check the stopping criterion
        if error < tol and i > 0:
            print(f"✅ Tolerance reached after {i+1} iterations.")
            break
            
        # Update x_i for the next iteration
        x_i = x_next
        
    else:
        print(f"⚠️ Maximum iterations ({max_iter}) reached without meeting the tolerance.")

    # Create the DataFrame from the results
    df_results = pd.DataFrame(results, columns=['i', 'x_i', '|x_{i+1} - x_i|'])
    return df_results, x_i

# 2. Set parameters and run the calculations
x0 = 0.0 # Initial guess for the root
tolerance = 1e-5 

# Execute the Newton-Raphson method
results_df, root_approx = newton_raphson(x0, tol=tolerance)
print("\n--- Newton-Raphson Results Table ---")
# Display the table using Markdown format
print(results_df.to_markdown(index=False, numalign="left"))


# 3. Plot the function and show the convergence
def plot_newton_raphson(func, df_results):
    """
    Plots the function and the iteration points.
    """
    
    # Determine the plot range based on the iteration points
    x_min = df_results['x_i'].min() - 1 
    x_max = df_results['x_i'].max() + 1
    
    # Create x and y values for plotting the function
    x_vals = np.linspace(x_min, x_max, 500)
    y_vals = func(x_vals)

    plt.figure(figsize=(10, 6))
    
    # Plot the function
    plt.plot(x_vals, y_vals, label='$f(x) = x^3 - 8x + 5$', color='blue')
    
    # Plot the x-axis (y=0 line)
    plt.axhline(0, color='black', linestyle='--', linewidth=0.8)
    
    # Plot the iteration points
    iteration_points_x = df_results['x_i'].iloc[1:]
    iteration_points_y = func(iteration_points_x)
    
    plt.scatter(iteration_points_x, iteration_points_y, color='red', marker='o', label='Iteration Points $x_i$')
    plt.scatter(df_results['x_i'].iloc[0], f(df_results['x_i'].iloc[0]), color='green', marker='s', label='$x_0$ Initial Guess')
    
    # Highlight the approximate root
    final_root = df_results['x_i'].iloc[-1]
    plt.scatter(final_root, 0, color='purple', marker='*', s=150, label='Approximate Root')
    
    # Add labels and title
    plt.xlabel('x')
    plt.ylabel('f(x)')
    plt.title('Convergence of Newton-Raphson Method for $f(x) = x^3 - 8x + 5$')
    plt.legend()
    plt.grid(True)
    plt.show()

# Plot the results
plot_newton_raphson(f, results_df)