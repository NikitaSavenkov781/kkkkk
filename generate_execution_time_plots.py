import pandas as pd
import matplotlib.pyplot as plt

# Read CSV file
df = pd.read_csv('execution_times.csv', index_col=0)

# Create individual plots for each algorithm
for column in df.columns:
    plt.figure(figsize=(10, 6))
    
    # Explicit conversion to NumPy arrays
    x_vals = df.index.to_numpy()  # Convert index to NumPy array
    y_vals = df[column].to_numpy()  # Convert column data to NumPy array
    
    plt.plot(x_vals, y_vals, 
             marker='o', 
             linestyle='-', 
             linewidth=2,
             markersize=8)
    
    plt.title(f"Время исполнения: {column.replace('_', ' ').title()}", fontsize=14)
    plt.xlabel('Количество точек', fontsize=12)
    plt.ylabel('Время исполнения (секунд)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.xticks(x_vals)  # Use our converted x values
    
    plt.savefig(f'{column}_performance.png', bbox_inches='tight', dpi=150)
    plt.close()

print("4 plots generated successfully!")
