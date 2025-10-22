import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Read CSV file with standard deviation data
df = pd.read_csv('area_std.csv', index_col=0)

# Create individual plots for each polygon type
for column in df.columns:
    plt.figure(figsize=(10, 6))
    
    # Convert to numpy arrays explicitly
    x_points = df.index.to_numpy()
    y_deviation = df[column].to_numpy()
    
    # Create plot with styling
    plt.plot(x_points, y_deviation, 
             marker='D',  # Diamond markers
            #  linestyle='--', 
             linewidth=1.5,
             markersize=8,
             color='#2c7bb6')  # Professional blue color
    
    # Configure plot appearance
    plt.title(f"Стандартное отклонение % от площади полигона: {column.replace('_', ' ').title()}", pad=20, fontsize=14)
    plt.xlabel('Количество точек', labelpad=15, fontsize=12)
    plt.ylabel('Стандартное отклонение', labelpad=15, fontsize=12)
    plt.grid(True, linestyle=':', alpha=0.5)
    plt.xticks(x_points)
    
    # Add data labels for clarity
    for x, y in zip(x_points, y_deviation):
        plt.text(x, y, f'{y:.2f}', 
                 ha='center', 
                 va='bottom',
                 fontsize=9)
    
    # Save and close figure
    plt.savefig(f'std_dev_{column}.png', 
                bbox_inches='tight', 
                dpi=150,
                facecolor='white')  # White background
    plt.close()

print("4 standard deviation plots created successfully!")
