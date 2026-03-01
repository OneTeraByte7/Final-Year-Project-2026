import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Rectangle
import os

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 8)
plt.rcParams['font.size'] = 10

def load_simulation_data(filepath='Python_ml/data/simulation_results.csv'):
    if not os.path.exists(filepath):
        print(f"ERROR: File not found: {filepath}")
        print("Please copy simulations_results.csv from C++ output to data/folder")
        return None
    
    df = pd.read_csv(filepath)
    print(f"Loaded {len(df)} timestamp from simulations")
    return df

def plot_comprehensive_analysis(df, save_path='visualizations/simulations_analysis.png'):
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    #for fitness
    ax1 = fig.add_subplot(gs[0, :2])
    ax1.plot(df['time'], df['fitness'], linewidth=2, color = '#2E86AB')
    ax1.fill_between(df['time'], df['fitness'], alpha=0.3, color='#2E86AB')
    ax1.set_xlabel('Time (s)', fontsize=12)
    ax1.set_ylabel('Global Fitness', fontsize=12)
    ax1.set_title('Swarm Fitness Evolution', fontsize=14, fontweight='bold')
    ax1.grid(alpha=0.3)
    
    # for battery depletion
    ax2 = fig.add_subplot(gs[1, :2])
    ax2.plot(df['time'], df['avg_battery'], linewidth=2, color='#A23B72')
    ax2.fill_between(df['time'], df['avg_battery'], alpha=0.3, color='#A23B72')
    ax2.axhline(y=70, color='green', linestyle='--', alpha=0.5, label='High')
    ax2.axhline(y=40, color='orange', linestyle='--', alpha=0.5, label='Low')
    ax2.axhline(y=20, color='red', linestyle='--', alpha=0.5, label='Critical')
    ax2.set_xlabel('Time (s)', fontsize=12)
    ax2.set_ylabel('Battery (%)', fontsize=12)
    ax2.set_title('Average Battery Level', fontsize=14, fontweight='bold')
    ax2.legend(loc='lower left')
    ax2.grid(alpha=0.3)
    
    #role distribution
    ax3 = fig.add_subplot(gs[2, :2])
    ax3.stackplot(df['time'],
                  df['leaders'], df['workers'], df['scouts'],
                  df['relays'], df['standby'],
                  labels=['Leaders', 'Workers', 'Scouts', 'Relays', 'Standby'],
                  colors=['#E63946', '#F77F00', '#06AED5', '#118AB2', '#073B4C'],
                  alpha=0.8)
    
    ax3.set_xlabel('Time (s)', fontsize=12)
    ax3.set_ylabel('Number of Drones', fontsize=12)
    ax3.set_title('Role Distribution Over Time', fontsize=14, fontweight='bold')
    ax3.legend(loc='upper right', framealpha=0.9)
    ax3.grid(alpha=0.3)
    
    
    #task coompletion
    if 'tasks_done' in df.columns:
        ax4 = fig.add_subplot(gs[0,2])
        ax4.plot(df['time'], df['tasks_done'], linewidth=3, color='#06AED5', marker='o', markersize=3)
        max_tasks = df['tasks_done'].max()
        ax4.axhline(y=max_tasks, color='green', linestyle='--', alpha=0.5)
        ax4.fill_between(df['time'], df['tasks_done'], alpha=0.3, color='#06AED5')
        ax4.set_xlabel('Time (s)', fontsize=11)
        ax4.set_ylabel('Tasks Done', fontsize=11)
        ax4.set_title('Task Completion', fontsize=12, fontweight='bold')
        ax4.grid(alpha=0.3)
        
    #Collsiosn avoidance
    if 'collisions_avoided' in df.columns:
        ax5 = fig.add_subplot(gs[1,2])
        ax5.plot(df['time'], df['collisions_avoided'], linewidth=2, color='#E63946')
        ax5.fill_between(df['time'], df['collisions_avoided'], alpha=0.3, color='#E63946')
        ax5.set_xlabel('Time (s)', fontsize=12)
        ax5.set_ylabel('Collision Avoided', fontsize=11)
        ax5.set_title('Collisions Avoidance', fontsize=12, fontweight='bold')
        ax5.grid(alpha=0.3)
        
    #switching roles
    if 'role_switches' in df.columns:
        ax6 =fig.add_subplot(gs[2,2])
        ax6.plot(df['time'], df['role_switches'], linewidth=2, color='#F77F00')
        ax6.fill_between(df['time'], df['role_switches'], alpha=0.3, color='#F77F00')
        ax6.set_xlabel('Time (s)', fontsize=11)
        ax6.set_ylabel('Total Switches', fontsize=11)
        ax6.set_title('Role Adaptation', fontsize=12, fontweight='bold')
        ax6.grid(alpha=0.3)
        
    plt.suptitle("DAMES Swarm Performance Analysis", fontsize=16, fontweight='bold', y=0.995)
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches = 'tight')
    print(f"\n Analysis plot saved to {save_path}")
    plt.close()
    
def generate_summary_stats(df):
    print("\n" + "="*60)
    print("Simulation Summary Statistics")
    print("="*60)
    
    print(f"\n Duration: {df['time'].max():.1f}s ({len(df)} timestamps)")
    
    print(f"\n Fitness:")
    print(f"Initial: {df['fitness'].iloc[0]:.4f}")
    print(f"Final: {df['fitness'].iloc[-1]:.4f}")
    print(f"Peak: {df['fitness'].max():.4f}")
    print(f"Average: {df['fitness'].mean():.4f}")
    
    print(f"\n Battery:")
    print(f"Initial: {df['avg_battery'].iloc[0]:.1f}%")
    print(f"Final: {df['avg_battery'].iloc[-1]:.1f}%")
    print(f"Consumed: {df['avg_battery'].iloc[0] - df['avg_battery'].iloc[-1]:.1f}%")
    
    print(f"\n Roles (Final):")
    print(f" Leaders: {df['leaders'].iloc[-1]}")
    print(f" Workers: {df['workers'].iloc[-1]}")
    print(f" Scouts: {df['scouts'].iloc[-1]}")
    print(f" Relays: {df['relays'].iloc[-1]}")
    print(f" Standby: {df['standby'].iloc[-1]}")
    
    if 'tasks_done' in df.columns:
        print(f"\n Tasks Completed: {df['tasks_done'].iloc[-1]}")
        
    if 'collisions_avoided' in df.columns:
        print(f"\n Collisions Avoided: {df['collisions_avoided'].iloc[-1]}")
        
    if 'role_switches' in df.columns:
        print(f"\n Role Switches: {df['role_switches'].iloc[-1]}")
        
    if 'mutation_rate' in df.columns:
        print(f"\n Mutation Rate:")
        print(f" Initial: {df['mutation_rate'].iloc[0]:.4f}")
        print(f" Final: {df['mutation_rate'].iloc[-1]:.4f}")
        
def plot_role_heatmap(df, save_path='visualizations/role_heatmap.png'):
    step = max(1, len(df) // 50)
    df_sub = df.iloc[::step]
    
    role_data = df_sub[['leaders', 'workers', 'scouts', 'relays', 'standby']].T
    
    plt.figure(figsize=(14, 6))
    sns.heatmap(role_data, cmap='YlOrRd', cbar_kws={'label': 'Number of Drones'},
                xticklabels=df_sub['time'].round(1).astype(str),
                yticklabels=['Leaders', 'Workers', "Scouts", 'Relays', 'Standby'])
    
    plt.xlabel('Time (s)', fontsize=12)
    plt.ylabel('Role', fontsize=12)
    plt.title("Role Distribution Heatmap", fontsize=14, fontweight='bold')
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Role heatmap saved to {save_path}")
    plt.close()
    
def analyze_ml_data(filepath='Python_ml/data/ml_training_data.csv'):
    """Analyze ML training data distribution"""
    
    if not os.path.exists(filepath):
        print(f"\nWarning: ML data file not found: {filepath}")
        return
    
    df = pd.read_csv(filepath)
    print(f"\n✓ Loaded {len(df)} ML training samples")
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    
    # Role distribution
    role_names = ['Leader', 'Scout', 'Worker', 'Relay', 'Standby']
    role_counts = df['role'].value_counts().sort_index()
    present_roles = [role_names[i] for i in role_counts.index]
    
    axes[0, 0].bar(range(len(role_counts)), role_counts.values, 
                   color=['#E63946', '#F77F00', '#06AED5', '#118AB2', '#073B4C'][:len(role_counts)])
    axes[0, 0].set_xticks(range(len(role_counts)))
    axes[0, 0].set_xticklabels(present_roles, rotation=45)
    axes[0, 0].set_ylabel('Count')
    axes[0, 0].set_title('Role Distribution')
    axes[0, 0].grid(alpha=0.3)
    
    # Battery distribution
    axes[0, 1].hist(df['battery'], bins=30, color='#A23B72', alpha=0.7, edgecolor='black')
    axes[0, 1].axvline(df['battery'].mean(), color='red', linestyle='--', 
                       label=f'Mean: {df["battery"].mean():.1f}%')
    axes[0, 1].set_xlabel('Battery (%)')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].set_title('Battery Distribution')
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)
    
    # Fitness distribution
    axes[0, 2].hist(df['fitness'], bins=30, color='#2E86AB', alpha=0.7, edgecolor='black')
    axes[0, 2].axvline(df['fitness'].mean(), color='red', linestyle='--',
                       label=f'Mean: {df["fitness"].mean():.3f}')
    axes[0, 2].set_xlabel('Fitness')
    axes[0, 2].set_ylabel('Frequency')
    axes[0, 2].set_title('Fitness Distribution')
    axes[0, 2].legend()
    axes[0, 2].grid(alpha=0.3)
    
    # Position distribution XY
    axes[1, 0].hexbin(df['pos_x'], df['pos_y'], gridsize=30, cmap='viridis', mincnt=1)
    axes[1, 0].set_xlabel('X Position')
    axes[1, 0].set_ylabel('Y Position')
    axes[1, 0].set_title('Spatial Distribution (XY)')
    
    # Velocity magnitude
    df['vel_mag'] = np.sqrt(df['vel_x']**2 + df['vel_y']**2 + df['vel_z']**2)
    axes[1, 1].hist(df['vel_mag'], bins=30, color='#06AED5', alpha=0.7, edgecolor='black')
    axes[1, 1].axvline(df['vel_mag'].mean(), color='red', linestyle='--',
                       label=f'Mean: {df["vel_mag"].mean():.2f} m/s')
    axes[1, 1].set_xlabel('Velocity Magnitude (m/s)')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].set_title('Velocity Distribution')
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)
    
    # Fitness vs Battery scatter
    axes[1, 2].scatter(df['battery'], df['fitness'], 
                       c=df['role'], cmap='tab10', alpha=0.5, s=1)
    axes[1, 2].set_xlabel('Battery (%)')
    axes[1, 2].set_ylabel('Fitness')
    axes[1, 2].set_title('Fitness vs Battery')
    axes[1, 2].grid(alpha=0.3)
    
    plt.suptitle('ML Training Data Analysis', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    save_path = 'visualizations/ml_data_analysis.png'
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ ML data analysis saved to {save_path}")
    plt.close()
    
def main():
    print("\n" + "="*60)
    print("DAMES Simulation Data Analysis")
    print("="*60)
    
    df = load_simulation_data()
    if df is None:
        return
    generate_summary_stats(df)
    
    plot_comprehensive_analysis(df)
    plot_role_heatmap(df)
    analyze_ml_data()
    
    print("\n" + "=" * 60)
    print("Analysis Complete")
    print("="*60)
    print("Output files:")
    print("-> visualizations/simulations_analysis.png")
    print("-> visualizations/role_heatmap.png")
    print("-> visualizations/ml_data_analysis.png")
    
if __name__ == '__main__':
    main()