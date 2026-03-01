import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import os


def load_ml_data(filepath='Python_ml/data/ml_training_data.csv'):
    """Load ML training data with drone positions"""
    if not os.path.exists(filepath):
        print(f"ERROR: File not found: {filepath}")
        return None
    
    df = pd.read_csv(filepath)
    print(f"✓ Loaded {len(df)} drone state records")
    return df


def create_3d_swarm_plot(df, sample_size=2000):
    """Create interactive 3D scatter plot of swarm"""
    
    # Sample data for performance
    if len(df) > sample_size:
        df_plot = df.sample(n=sample_size, random_state=42)
    else:
        df_plot = df
    
    # Role names and colors
    role_names = {0: 'Leader', 1: 'Scout', 2: 'Worker', 3: 'Relay', 4: 'Standby'}
    df_plot['role_name'] = df_plot['role'].map(role_names)
    
    colors = {
        'Leader': '#E63946',
        'Scout': '#F77F00',
        'Worker': '#06AED5',
        'Relay': '#118AB2',
        'Standby': '#073B4C'
    }
    
    # Create 3D scatter
    fig = go.Figure()
    
    for role_name in colors.keys():
        mask = df_plot['role_name'] == role_name
        data = df_plot[mask]
        
        if len(data) > 0:
            fig.add_trace(go.Scatter3d(
                x=data['pos_x'],
                y=data['pos_y'],
                z=data['pos_z'],
                mode='markers',
                name=role_name,
                marker=dict(
                    size=4,
                    color=colors[role_name],
                    opacity=0.7
                ),
                text=[f"{role_name}<br>Battery: {b:.1f}%<br>Fitness: {f:.3f}" 
                      for b, f in zip(data['battery'], data['fitness'])],
                hovertemplate='<b>%{text}</b><br>Pos: (%{x:.1f}, %{y:.1f}, %{z:.1f})<extra></extra>'
            ))
    
    fig.update_layout(
        title='DAMES Swarm 3D Visualization',
        scene=dict(
            xaxis_title='X Position (m)',
            yaxis_title='Y Position (m)',
            zaxis_title='Z Position (m)',
            bgcolor='#F5F5F5',
            xaxis=dict(gridcolor='white', backgroundcolor='#F5F5F5'),
            yaxis=dict(gridcolor='white', backgroundcolor='#F5F5F5'),
            zaxis=dict(gridcolor='white', backgroundcolor='#F5F5F5'),
        ),
        width=1200,
        height=800,
        showlegend=True,
        legend=dict(x=0.02, y=0.98),
        hovermode='closest'
    )
    
    save_path = 'visualizations/swarm_3d_interactive.html'
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.write_html(save_path)
    print(f"\n✓ Interactive 3D visualization saved to {save_path}")
    print("  Open in browser to interact with the plot")
    
    return fig


def create_trajectory_animation(df, num_frames=50):
    """Create animated trajectory visualization"""
    
    # Sample evenly across timeline
    step = max(1, len(df) // (num_frames * 25))  # 25 drones
    df_anim = df.iloc[::step].copy()
    
    # Assign drone IDs (assuming data is temporally ordered)
    df_anim['drone_id'] = df_anim.index % 25
    df_anim['frame'] = df_anim.index // 25
    
    # Limit to first num_frames
    df_anim = df_anim[df_anim['frame'] < num_frames]
    
    role_names = {0: 'Leader', 1: 'Scout', 2: 'Worker', 3: 'Relay', 4: 'Standby'}
    df_anim['role_name'] = df_anim['role'].map(role_names)
    
    # Create animated scatter
    fig = px.scatter_3d(
        df_anim,
        x='pos_x', y='pos_y', z='pos_z',
        animation_frame='frame',
        color='role_name',
        color_discrete_map={
            'Leader': '#E63946',
            'Scout': '#F77F00',
            'Worker': '#06AED5',
            'Relay': '#118AB2',
            'Standby': '#073B4C'
        },
        hover_data=['battery', 'fitness'],
        title='DAMES Swarm Animation'
    )
    
    fig.update_traces(marker=dict(size=6))
    
    fig.update_layout(
        scene=dict(
            xaxis_title='X Position (m)',
            yaxis_title='Y Position (m)',
            zaxis_title='Z Position (m)',
        ),
        width=1200,
        height=800
    )
    
    save_path = 'visualizations/swarm_animation.html'
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.write_html(save_path)
    print(f"✓ Animation saved to {save_path}")
    
    return fig


def create_velocity_field(df, grid_resolution=10):
    """Create 3D velocity field visualization"""
    
    # Sample and grid the data
    sample = df.sample(min(1000, len(df)), random_state=42)
    
    # Create grid
    x_bins = np.linspace(sample['pos_x'].min(), sample['pos_x'].max(), grid_resolution)
    y_bins = np.linspace(sample['pos_y'].min(), sample['pos_y'].max(), grid_resolution)
    z_bins = np.linspace(sample['pos_z'].min(), sample['pos_z'].max(), grid_resolution)
    
    # Bin data and average velocities
    sample['x_bin'] = pd.cut(sample['pos_x'], bins=x_bins, labels=False)
    sample['y_bin'] = pd.cut(sample['pos_y'], bins=y_bins, labels=False)
    sample['z_bin'] = pd.cut(sample['pos_z'], bins=z_bins, labels=False)
    
    grouped = sample.groupby(['x_bin', 'y_bin', 'z_bin']).agg({
        'pos_x': 'mean',
        'pos_y': 'mean',
        'pos_z': 'mean',
        'vel_x': 'mean',
        'vel_y': 'mean',
        'vel_z': 'mean'
    }).reset_index()
    
    # Create cone plot for velocity field
    fig = go.Figure(data=go.Cone(
        x=grouped['pos_x'],
        y=grouped['pos_y'],
        z=grouped['pos_z'],
        u=grouped['vel_x'],
        v=grouped['vel_y'],
        w=grouped['vel_z'],
        colorscale='Viridis',
        sizemode='absolute',
        sizeref=0.5,
        showscale=True,
        colorbar=dict(title='Velocity<br>Magnitude')
    ))
    
    fig.update_layout(
        title='Swarm Velocity Field',
        scene=dict(
            xaxis_title='X Position (m)',
            yaxis_title='Y Position (m)',
            zaxis_title='Z Position (m)',
            aspectmode='data'
        ),
        width=1200,
        height=800
    )
    
    save_path = 'visualizations/velocity_field.html'
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.write_html(save_path)
    print(f"✓ Velocity field saved to {save_path}")


def main():
    """Main visualization pipeline"""
    
    print("\n" + "="*60)
    print("DAMES 3D VISUALIZATION")
    print("="*60)
    
    # Load data
    df = load_ml_data()
    if df is None:
        return
    
    print("\nGenerating visualizations...")
    
    # Create visualizations
    create_3d_swarm_plot(df)
    create_trajectory_animation(df)
    create_velocity_field(df)
    
    print("\n" + "="*60)
    print("VISUALIZATION COMPLETE!")
    print("="*60)
    print("Output files (open in browser):")
    print("  • visualizations/swarm_3d_interactive.html")
    print("  • visualizations/swarm_animation.html")
    print("  • visualizations/velocity_field.html")


if __name__ == '__main__':
    main()
