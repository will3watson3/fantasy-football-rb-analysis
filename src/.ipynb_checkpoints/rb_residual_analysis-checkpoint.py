"""
RB Residual Analysis Module
===========================
Analyzes how far RBs performed from expected based on team offense quality.
Investigates whether over/underperformance is due to carries, efficiency, or other factors.

Usage:
    from rb_residual_analysis import analyze_rb_residuals, plot_residual_analysis, create_performance_report
    
    # Run analysis
    rb_analysis, model, causes = analyze_rb_residuals(
        fantasy_plus_offense, 
        year=2024,
        carries_col='carries',
        rushing_yards_col='rushing_yards',
        rushing_tds_col='rushing_tds'
    )
    
    # Create visualization
    plot_residual_analysis(rb_analysis, year=2024, model=model)
    
    # Generate report
    create_performance_report(rb_analysis, year=2024, causes=causes)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from scipy import stats


def analyze_rb_residuals(fantasy_plus_offense, 
                         year,
                         offense_col='good_offense_score',
                         fppg_col='fppg',
                         carries_col='carries',
                         rushing_yards_col=None,
                         rushing_tds_col=None,
                         receptions_col=None,
                         rec_yards_col=None,
                         rec_tds_col=None,
                         position_col='position',
                         name_col='clean_name',
                         team_col='team'):
    """
    Calculate how far each RB was from predicted performance based on team offense.
    
    Parameters:
    -----------
    fantasy_plus_offense : pd.DataFrame
        DataFrame containing fantasy and team offense data
    year : int
        Year of analysis (for labeling)
    offense_col : str
        Column name for team offense score
    fppg_col : str
        Column name for fantasy points per game
    carries_col : str
        Column name for carries
    rushing_yards_col : str, optional
        Column name for rushing yards
    rushing_tds_col : str, optional
        Column name for rushing touchdowns
    receptions_col : str, optional
        Column name for receptions
    rec_yards_col : str, optional
        Column name for receiving yards
    rec_tds_col : str, optional
        Column name for receiving touchdowns
    position_col : str
        Column name for position
    name_col : str
        Column name for player name
    team_col : str
        Column name for team
    
    Returns:
    --------
    rb_data : pd.DataFrame
        DataFrame with residuals and analysis columns added
    model : LinearRegression
        Fitted regression model
    causes : dict
        Dictionary of correlations showing what drives residuals
    """
    
    print(f"\n{'='*80}")
    print(f"RUNNING RESIDUAL ANALYSIS FOR {year}")
    print(f"{'='*80}\n")
    
    # Filter to RBs with valid data
    rb_data = fantasy_plus_offense[
        (fantasy_plus_offense[position_col] == 'RB') & 
        (fantasy_plus_offense[fppg_col].notna()) &
        (fantasy_plus_offense[offense_col].notna())
    ].copy()
    
    print(f"[INFO] Analyzing {len(rb_data)} RBs")
    
    # Ensure carries column exists
    if carries_col not in rb_data.columns:
        print(f"[WARNING] '{carries_col}' column not found. Residual causes will be limited.")
        rb_data[carries_col] = np.nan
    
    # Fit regression model: team_offense -> fantasy_points
    X = rb_data[[offense_col]].values
    y = rb_data[fppg_col].values
    
    model = LinearRegression()
    model.fit(X, y)
    
    # Calculate predictions and residuals
    rb_data['predicted_fppg'] = model.predict(X)
    rb_data['residual'] = rb_data[fppg_col] - rb_data['predicted_fppg']
    rb_data['residual_pct'] = (rb_data['residual'] / rb_data['predicted_fppg']) * 100
    rb_data['abs_residual'] = rb_data['residual'].abs()
    
    # Categorize performance
    std_residual = rb_data['residual'].std()
    rb_data['performance_category'] = pd.cut(
        rb_data['residual'],
        bins=[-np.inf, -std_residual, std_residual, np.inf],
        labels=['Underperformer', 'As Expected', 'Overperformer']
    )
    
    # Count categories
    print(f"\n[RESULTS] Performance Categories:")
    print(rb_data['performance_category'].value_counts())
    
    # Calculate derived metrics if columns are available
    causes = {}
    
    # Yards per carry
    if rushing_yards_col and rushing_yards_col in rb_data.columns:
        rb_data['ypc'] = rb_data[rushing_yards_col] / rb_data[carries_col]
        rb_data['ypc'] = rb_data['ypc'].replace([np.inf, -np.inf], np.nan)
        causes['ypc'] = rb_data[['residual', 'ypc']].corr().iloc[0, 1]
    
    # TD rate (TDs per carry)
    if rushing_tds_col and rushing_tds_col in rb_data.columns:
        rb_data['td_rate'] = rb_data[rushing_tds_col] / rb_data[carries_col]
        rb_data['td_rate'] = rb_data['td_rate'].replace([np.inf, -np.inf], np.nan)
        causes['td_rate'] = rb_data[['residual', 'td_rate']].corr().iloc[0, 1]
    
    # Receiving points
    if (receptions_col and receptions_col in rb_data.columns and 
        rec_yards_col and rec_yards_col in rb_data.columns):
        
        rec_td_points = 0
        if rec_tds_col and rec_tds_col in rb_data.columns:
            rec_td_points = rb_data[rec_tds_col] * 6
        
        rb_data['rec_points'] = (rb_data[receptions_col] * 1 + 
                                 rb_data[rec_yards_col] * 0.1 + 
                                 rec_td_points)
        causes['rec_points'] = rb_data[['residual', 'rec_points']].corr().iloc[0, 1]
    
    # Rushing points
    if rushing_yards_col and rushing_tds_col:
        if rushing_yards_col in rb_data.columns and rushing_tds_col in rb_data.columns:
            rb_data['rush_points'] = (rb_data[rushing_yards_col] * 0.1 + 
                                     rb_data[rushing_tds_col] * 6)
            causes['rush_points'] = rb_data[['residual', 'rush_points']].corr().iloc[0, 1]
    
    # Carries impact (most important)
    if carries_col in rb_data.columns and rb_data[carries_col].notna().sum() > 0:
        causes['carries'] = rb_data[['residual', carries_col]].corr().iloc[0, 1]
    
    # Model fit statistics
    r2 = model.score(X, y)
    print(f"\n[MODEL] R² Score: {r2:.3f}")
    print(f"[MODEL] Average Residual: {rb_data['residual'].mean():.2f}")
    print(f"[MODEL] Residual Std Dev: {rb_data['residual'].std():.2f}")
    
    if causes:
        print(f"\n[CAUSES] Residual Drivers (Correlations):")
        for cause, corr in sorted(causes.items(), key=lambda x: abs(x[1]), reverse=True):
            print(f"  {cause:20s}: {corr:7.3f}")
    
    return rb_data, model, causes


def plot_residual_analysis(rb_data, year, model,
                           offense_col='good_offense_score',
                           fppg_col='fppg',
                           carries_col='carries',
                           name_col='clean_name',
                           team_col='team',
                           save_path=None):
    """
    Create comprehensive visualization of residual analysis.
    
    Parameters:
    -----------
    rb_data : pd.DataFrame
        DataFrame with residual analysis results
    year : int
        Year of analysis
    model : LinearRegression
        Fitted regression model
    offense_col : str
        Column name for team offense score
    fppg_col : str
        Column name for fantasy points per game
    carries_col : str
        Column name for carries
    name_col : str
        Column name for player name
    team_col : str
        Column name for team
    save_path : str, optional
        Custom path to save the figure
    """
    
    fig, axes = plt.subplots(2, 2, figsize=(20, 16))
    
    # ========================================================================
    # PLOT 1: Main residual plot with performance categories
    # ========================================================================
    ax1 = axes[0, 0]
    
    colors = {
        'Overperformer': '#2ecc71',  # Green
        'As Expected': '#95a5a6',     # Gray
        'Underperformer': '#e74c3c'   # Red
    }
    
    for category, color in colors.items():
        mask = rb_data['performance_category'] == category
        data = rb_data[mask]
        
        # Use carries for size if available
        if carries_col in rb_data.columns and data[carries_col].notna().sum() > 0:
            sizes = data[carries_col] * 3
        else:
            sizes = 200
            
        ax1.scatter(data[offense_col], data[fppg_col], 
                   s=sizes, c=color, alpha=0.6, 
                   label=f"{category} (n={len(data)})", 
                   edgecolors='black', linewidth=0.8)
    
    # Add regression line
    x_line = np.linspace(rb_data[offense_col].min(), 
                        rb_data[offense_col].max(), 100)
    y_line = model.predict(x_line.reshape(-1, 1))
    ax1.plot(x_line, y_line, 'b--', linewidth=3, label='Expected Performance', alpha=0.8)
    
    # Label top 5 over/underperformers
    top_over = rb_data.nlargest(5, 'residual')
    top_under = rb_data.nsmallest(5, 'residual')
    
    for _, player in top_over.iterrows():
        ax1.annotate(player[name_col], 
                    xy=(player[offense_col], player[fppg_col]),
                    xytext=(10, 10), textcoords='offset points',
                    fontsize=9, color='darkgreen', fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.4', facecolor='#d5f4e6', 
                             edgecolor='darkgreen', linewidth=1.5),
                    arrowprops=dict(arrowstyle='->', color='darkgreen', lw=1.5))
    
    for _, player in top_under.iterrows():
        ax1.annotate(player[name_col],
                    xy=(player[offense_col], player[fppg_col]),
                    xytext=(10, -15), textcoords='offset points',
                    fontsize=9, color='darkred', fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.4', facecolor='#fadbd8',
                             edgecolor='darkred', linewidth=1.5),
                    arrowprops=dict(arrowstyle='->', color='darkred', lw=1.5))
    
    ax1.set_xlabel('Team Offense Score', fontsize=13, fontweight='bold')
    ax1.set_ylabel('Actual Fantasy PPG', fontsize=13, fontweight='bold')
    ax1.set_title(f'{year} RB Performance vs Team Offense\n(Size = Carries | Green = Beat Expectations | Red = Missed Expectations)', 
                 fontsize=15, fontweight='bold', pad=20)
    ax1.legend(loc='upper left', fontsize=10, framealpha=0.9)
    ax1.grid(True, alpha=0.3, linestyle='--')
    
    # Add R² to plot
    r2 = model.score(rb_data[[offense_col]].values, rb_data[fppg_col].values)
    ax1.text(0.98, 0.02, f'R² = {r2:.3f}', transform=ax1.transAxes,
            fontsize=12, verticalalignment='bottom', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='black'))
    
    # ========================================================================
    # PLOT 2: Residuals vs Carries (workload effect)
    # ========================================================================
    ax2 = axes[0, 1]
    
    if carries_col in rb_data.columns and rb_data[carries_col].notna().sum() > 0:
        scatter2 = ax2.scatter(rb_data[carries_col], rb_data['residual'],
                              c=rb_data['residual'], cmap='RdYlGn', vmin=-8, vmax=8,
                              s=250, alpha=0.7, edgecolors='black', linewidth=1)
        ax2.axhline(y=0, color='blue', linestyle='--', linewidth=2.5, label='Expected Performance', alpha=0.8)
        
        # Add trend line
        valid_data = rb_data[[carries_col, 'residual']].dropna()
        if len(valid_data) > 2:
            z = np.polyfit(valid_data[carries_col], valid_data['residual'], 1)
            p = np.poly1d(z)
            x_trend = np.linspace(valid_data[carries_col].min(), valid_data[carries_col].max(), 100)
            ax2.plot(x_trend, p(x_trend), "purple", linestyle='-', linewidth=2, alpha=0.6, label='Trend')
        
        ax2.set_xlabel('Total Carries', fontsize=13, fontweight='bold')
        ax2.set_ylabel('Performance vs Expected (FPPG)', fontsize=13, fontweight='bold')
        ax2.set_title('Does Workload Explain Over/Underperformance?', fontsize=15, fontweight='bold', pad=20)
        plt.colorbar(scatter2, ax=ax2, label='Residual (FPPG)')
        ax2.grid(True, alpha=0.3, linestyle='--')
        ax2.legend(loc='best', fontsize=10)
        
        # Add correlation
        corr_carries = rb_data[['residual', carries_col]].corr().iloc[0, 1]
        ax2.text(0.05, 0.95, f'Correlation: {corr_carries:.3f}\n{"🔥 STRONG" if abs(corr_carries) > 0.5 else "⚠️ WEAK"} Effect',
                transform=ax2.transAxes, fontsize=11, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8, edgecolor='black'))
    else:
        ax2.text(0.5, 0.5, 'Carries data not available', 
                transform=ax2.transAxes, ha='center', va='center', fontsize=14)
        ax2.set_title('Workload Analysis (No Data)', fontsize=15, fontweight='bold')
    
    # ========================================================================
    # PLOT 3: Residuals vs Efficiency (YPC)
    # ========================================================================
    ax3 = axes[1, 0]
    
    if 'ypc' in rb_data.columns and rb_data['ypc'].notna().sum() > 0:
        scatter3 = ax3.scatter(rb_data['ypc'], rb_data['residual'],
                              c=rb_data['residual'], cmap='RdYlGn', vmin=-8, vmax=8,
                              s=250, alpha=0.7, edgecolors='black', linewidth=1)
        ax3.axhline(y=0, color='blue', linestyle='--', linewidth=2.5, alpha=0.8)
        
        # Add trend line
        valid_data = rb_data[['ypc', 'residual']].dropna()
        if len(valid_data) > 2:
            z = np.polyfit(valid_data['ypc'], valid_data['residual'], 1)
            p = np.poly1d(z)
            x_trend = np.linspace(valid_data['ypc'].min(), valid_data['ypc'].max(), 100)
            ax3.plot(x_trend, p(x_trend), "purple", linestyle='-', linewidth=2, alpha=0.6)
        
        ax3.set_xlabel('Yards Per Carry', fontsize=13, fontweight='bold')
        ax3.set_ylabel('Performance vs Expected (FPPG)', fontsize=13, fontweight='bold')
        ax3.set_title('Does Efficiency Explain Over/Underperformance?', fontsize=15, fontweight='bold', pad=20)
        plt.colorbar(scatter3, ax=ax3, label='Residual (FPPG)')
        ax3.grid(True, alpha=0.3, linestyle='--')
        
        # Add correlation
        corr_ypc = rb_data[['residual', 'ypc']].corr().iloc[0, 1]
        ax3.text(0.05, 0.95, f'Correlation: {corr_ypc:.3f}\n{"🔥 STRONG" if abs(corr_ypc) > 0.5 else "⚠️ WEAK"} Effect',
                transform=ax3.transAxes, fontsize=11, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8, edgecolor='black'))
    else:
        ax3.text(0.5, 0.5, 'YPC data not available', 
                transform=ax3.transAxes, ha='center', va='center', fontsize=14)
        ax3.set_title('Efficiency Analysis (No Data)', fontsize=15, fontweight='bold')
    
    # ========================================================================
    # PLOT 4: Summary Table
    # ========================================================================
    ax4 = axes[1, 1]
    ax4.axis('off')
    
    top_5_over = rb_data.nlargest(5, 'residual')
    top_5_under = rb_data.nsmallest(5, 'residual')
    
    table_text = f"╔{'═'*76}╗\n"
    table_text += f"║ {'TOP 5 OVERPERFORMERS':^74s} ║\n"
    table_text += f"╠{'═'*76}╣\n"
    
    for idx, (_, row) in enumerate(top_5_over.iterrows(), 1):
        carries_str = f"{int(row[carries_col])}c" if carries_col in row and pd.notna(row[carries_col]) else "N/A"
        table_text += f"║ {idx}. {row[name_col][:18]:18s} ({row[team_col]:3s}) │ "
        table_text += f"Act: {row[fppg_col]:4.1f} │ Exp: {row['predicted_fppg']:4.1f} │ "
        table_text += f"+{row['residual']:4.1f} │ {carries_str:5s} ║\n"
    
    table_text += f"╠{'═'*76}╣\n"
    table_text += f"║ {'TOP 5 UNDERPERFORMERS':^74s} ║\n"
    table_text += f"╠{'═'*76}╣\n"
    
    for idx, (_, row) in enumerate(top_5_under.iterrows(), 1):
        carries_str = f"{int(row[carries_col])}c" if carries_col in row and pd.notna(row[carries_col]) else "N/A"
        table_text += f"║ {idx}. {row[name_col][:18]:18s} ({row[team_col]:3s}) │ "
        table_text += f"Act: {row[fppg_col]:4.1f} │ Exp: {row['predicted_fppg']:4.1f} │ "
        table_text += f"{row['residual']:5.1f} │ {carries_str:5s} ║\n"
    
    table_text += f"╚{'═'*76}╝"
    
    ax4.text(0.05, 0.98, table_text, transform=ax4.transAxes,
            fontsize=9.5, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='#f0f0f0', alpha=0.9, 
                     edgecolor='black', linewidth=2))
    
    plt.tight_layout()
    
    # Save figure
    if save_path is None:
        save_path = f'{year}_rb_residual_analysis.png'
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.show()
    
    print(f"\n✓ Visualization saved as '{save_path}'")


def create_performance_report(rb_data, year, causes=None,
                              name_col='clean_name',
                              team_col='team',
                              fppg_col='fppg',
                              offense_col='good_offense_score',
                              carries_col='carries',
                              n_top=10):
    """
    Generate detailed text report of over/underperformers with explanations.
    
    Parameters:
    -----------
    rb_data : pd.DataFrame
        DataFrame with residual analysis results
    year : int
        Year of analysis
    causes : dict, optional
        Dictionary of cause correlations
    name_col : str
        Column name for player name
    team_col : str
        Column name for team
    fppg_col : str
        Column name for fantasy points per game
    offense_col : str
        Column name for team offense score
    carries_col : str
        Column name for carries
    n_top : int
        Number of top over/underperformers to show
    """
    
    print(f"\n{'='*80}")
    print(f"{year} RB RESIDUAL ANALYSIS - DETAILED PERFORMANCE REPORT")
    print(f"{'='*80}\n")
    
    # ========================================================================
    # TOP OVERPERFORMERS
    # ========================================================================
    print("🟢 " + "="*78)
    print(f"   TOP {n_top} OVERPERFORMERS (Beat Expectations Based on Team Offense)")
    print("="*80)
    
    top_over = rb_data.nlargest(n_top, 'residual')
    
    for idx, (_, player) in enumerate(top_over.iterrows(), 1):
        print(f"\n{'─'*80}")
        print(f"#{idx} │ {player[name_col]} ({player[team_col]})")
        print(f"{'─'*80}")
        print(f"   📊 Actual FPPG:    {player[fppg_col]:6.2f}")
        print(f"   📈 Expected FPPG:  {player['predicted_fppg']:6.2f}")
        print(f"   ✨ Difference:     +{player['residual']:6.2f} ({player['residual_pct']:+.1f}%)")
        print(f"   🏈 Team Off Score: {player[offense_col]:6.3f}")
        
        if carries_col in player and pd.notna(player[carries_col]):
            print(f"   🏃 Total Carries:  {int(player[carries_col]):6d}")
        
        # Explain WHY they overperformed
        reasons = []
        
        if carries_col in rb_data.columns and pd.notna(player[carries_col]):
            carries_pct = rb_data[carries_col].rank(pct=True).loc[player.name]
            if carries_pct > 0.75:
                reasons.append(f"HIGH WORKLOAD (Top {int((1-carries_pct)*100)}% in carries)")
        
        if 'ypc' in rb_data.columns and pd.notna(player['ypc']):
            ypc_pct = rb_data['ypc'].rank(pct=True).loc[player.name]
            if ypc_pct > 0.75:
                reasons.append(f"HIGH EFFICIENCY ({player['ypc']:.2f} YPC, Top {int((1-ypc_pct)*100)}%)")
        
        if 'td_rate' in rb_data.columns and pd.notna(player['td_rate']):
            td_pct = rb_data['td_rate'].rank(pct=True).loc[player.name]
            if td_pct > 0.75:
                reasons.append(f"HIGH TD RATE ({player['td_rate']:.3f} TDs/carry)")
        
        if 'rec_points' in rb_data.columns and pd.notna(player['rec_points']):
            rec_pct = rb_data['rec_points'].rank(pct=True).loc[player.name]
            if rec_pct > 0.75:
                reasons.append(f"STRONG RECEIVING ({player['rec_points']:.1f} rec pts)")
        
        if reasons:
            print(f"\n   ⚡ Key Success Factors:")
            for reason in reasons:
                print(f"      • {reason}")
        else:
            print(f"\n   ⚠️  Overperformance not fully explained by available metrics")
            print(f"      Possible factors: TD luck, game script, qualitative talent")
    
    # ========================================================================
    # TOP UNDERPERFORMERS
    # ========================================================================
    print(f"\n\n{'='*80}")
    print("🔴 " + "="*78)
    print(f"   TOP {n_top} UNDERPERFORMERS (Missed Expectations Based on Team Offense)")
    print("="*80)
    
    top_under = rb_data.nsmallest(n_top, 'residual')
    
    for idx, (_, player) in enumerate(top_under.iterrows(), 1):
        print(f"\n{'─'*80}")
        print(f"#{idx} │ {player[name_col]} ({player[team_col]})")
        print(f"{'─'*80}")
        print(f"   📊 Actual FPPG:    {player[fppg_col]:6.2f}")
        print(f"   📈 Expected FPPG:  {player['predicted_fppg']:6.2f}")
        print(f"   💔 Difference:     {player['residual']:6.2f} ({player['residual_pct']:+.1f}%)")
        print(f"   🏈 Team Off Score: {player[offense_col]:6.3f}")
        
        if carries_col in player and pd.notna(player[carries_col]):
            print(f"   🏃 Total Carries:  {int(player[carries_col]):6d}")
        
        # Explain WHY they underperformed
        reasons = []
        
        if carries_col in rb_data.columns and pd.notna(player[carries_col]):
            carries_pct = rb_data[carries_col].rank(pct=True).loc[player.name]
            if carries_pct < 0.25:
                reasons.append(f"LOW WORKLOAD (Bottom {int(carries_pct*100)}% in carries)")
        
        if 'ypc' in rb_data.columns and pd.notna(player['ypc']):
            ypc_pct = rb_data['ypc'].rank(pct=True).loc[player.name]
            if ypc_pct < 0.25:
                reasons.append(f"LOW EFFICIENCY ({player['ypc']:.2f} YPC, Bottom {int(ypc_pct*100)}%)")
        
        if 'td_rate' in rb_data.columns and pd.notna(player['td_rate']):
            td_pct = rb_data['td_rate'].rank(pct=True).loc[player.name]
            if td_pct < 0.25:
                reasons.append(f"LOW TD RATE ({player['td_rate']:.3f} TDs/carry)")
        
        if 'rec_points' in rb_data.columns and pd.notna(player['rec_points']):
            rec_pct = rb_data['rec_points'].rank(pct=True).loc[player.name]
            if rec_pct < 0.25:
                reasons.append(f"LIMITED RECEIVING ({player['rec_points']:.1f} rec pts)")
        
        if reasons:
            print(f"\n   📉 Key Problem Areas:")
            for reason in reasons:
                print(f"      • {reason}")
        else:
            print(f"\n   ⚠️  Underperformance not fully explained by available metrics")
            print(f"      Possible factors: Injuries, RBBC, poor coaching, bad luck")
    
    # ========================================================================
    # SUMMARY STATISTICS
    # ========================================================================
    print(f"\n\n{'='*80}")
    print("📈 SUMMARY STATISTICS & RESIDUAL DRIVERS")
    print(f"{'='*80}\n")
    
    print(f"Model Performance:")
    print(f"  • R² Score:           {rb_data[['residual']].var().iloc[0] / rb_data[[fppg_col]].var().iloc[0]:.3f}")
    print(f"  • Mean Residual:      {rb_data['residual'].mean():+.3f} FPPG")
    print(f"  • Residual Std Dev:   {rb_data['residual'].std():.3f} FPPG")
    print(f"  • Sample Size:        {len(rb_data)} RBs")
    
    if causes:
        print(f"\n{'─'*80}")
        print("What Drives Over/Underperformance? (Correlation with Residuals)")
        print(f"{'─'*80}")
        
        sorted_causes = sorted(causes.items(), key=lambda x: abs(x[1]), reverse=True)
        for cause, corr in sorted_causes:
            strength = "🔥 STRONG" if abs(corr) > 0.5 else "⚠️  MODERATE" if abs(corr) > 0.3 else "   WEAK"
            print(f"  {strength} │ {cause:20s}: {corr:+7.3f}")
    
    print(f"\n{'='*80}\n")


def export_residuals_csv(rb_data, year, 
                         name_col='clean_name',
                         team_col='team',
                         fppg_col='fppg',
                         offense_col='good_offense_score',
                         carries_col='carries',
                         filename=None):
    """
    Export residual analysis results to CSV for further analysis.
    
    Parameters:
    -----------
    rb_data : pd.DataFrame
        DataFrame with residual analysis results
    year : int
        Year of analysis
    name_col, team_col, etc. : str
        Column names for export
    filename : str, optional
        Custom filename for export
    """
    
    # Select key columns for export
    export_cols = [name_col, team_col, fppg_col, 'predicted_fppg', 'residual', 
                   'residual_pct', 'performance_category', offense_col]
    
    # Add optional columns if they exist
    optional_cols = [carries_col, 'ypc', 'td_rate', 'rec_points', 'rush_points']
    for col in optional_cols:
        if col in rb_data.columns:
            export_cols.append(col)
    
    export_df = rb_data[export_cols].copy()
    export_df = export_df.sort_values('residual', ascending=False)
    
    if filename is None:
        filename = f'{year}_rb_residuals.csv'
    
    export_df.to_csv(filename, index=False)
    print(f"\n✓ Exported residual data to '{filename}'")
    
    return export_df


# ============================================================================
# CONVENIENCE FUNCTION: Run Full Analysis Pipeline
# ============================================================================

def run_full_analysis(fantasy_plus_offense, year, **kwargs):
    """
    Run complete residual analysis pipeline: analyze, plot, and report.
    
    Parameters:
    -----------
    fantasy_plus_offense : pd.DataFrame
        DataFrame containing fantasy and team offense data
    year : int
        Year of analysis
    **kwargs : 
        Additional parameters passed to analyze_rb_residuals()
    
    Returns:
    --------
    rb_data : pd.DataFrame
        DataFrame with full analysis results
    """
    
    # Step 1: Analyze
    rb_data, model, causes = analyze_rb_residuals(fantasy_plus_offense, year, **kwargs)
    
    # Step 2: Visualize
    plot_residual_analysis(rb_data, year, model, **{k: v for k, v in kwargs.items() 
                                                     if k in ['offense_col', 'fppg_col', 'carries_col', 
                                                             'name_col', 'team_col']})
    
    # Step 3: Report
    create_performance_report(rb_data, year, causes, **{k: v for k, v in kwargs.items() 
                                                         if k in ['name_col', 'team_col', 'fppg_col',
                                                                 'offense_col', 'carries_col']})
    
    # Step 4: Export
    export_residuals_csv(rb_data, year, **{k: v for k, v in kwargs.items() 
                                           if k in ['name_col', 'team_col', 'fppg_col',
                                                   'offense_col', 'carries_col']})
    
    return rb_data, model, causes


if __name__ == "__main__":
    print("RB Residual Analysis Module")
    print("=" * 80)
    print("\nThis module provides tools for analyzing RB performance vs expectations.")
    print("\nMain functions:")
    print("  • analyze_rb_residuals()      - Calculate residuals and causes")
    print("  • plot_residual_analysis()    - Create comprehensive visualization")
    print("  • create_performance_report() - Generate detailed text report")
    print("  • run_full_analysis()         - Run complete pipeline")
    print("\nImport this module in your notebook to use these functions.")