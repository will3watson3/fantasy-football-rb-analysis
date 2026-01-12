"""
Team Factors Analysis for RB Residuals
=======================================
Analyzes which TEAM-LEVEL offensive characteristics (explosive plays, red zone efficiency,
pressure rate, pace, etc.) cause RBs to have positive/negative residuals.

The goal: Identify what makes a team's offense conducive to RB fantasy overperformance.

Usage:
    from team_factors_residual_analysis import (
        calculate_team_factors,
        run_team_factors_regression,
        visualize_team_factors,
        identify_rb_friendly_offenses
    )
    
    # Calculate team factors from play-by-play data
    team_factors = calculate_team_factors(pbp_data, year=2024)
    
    # Run regression to see what factors drive positive residuals
    results = run_team_factors_regression(rb_data, team_factors, year=2024)
    
    # Visualize results
    visualize_team_factors(results, year=2024)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from scipy import stats
import warnings
warnings.filterwarnings('ignore')


def calculate_team_factors(pbp_data, year, team_col='posteam'):
    """
    Calculate team-level offensive factors from play-by-play data.
    
    Parameters:
    -----------
    pbp_data : pd.DataFrame
        Play-by-play data (already cleaned)
    year : int
        Year for the analysis
    team_col : str
        Column name for team
    
    Returns:
    --------
    team_factors : pd.DataFrame
        DataFrame with team-level offensive metrics
    """
    
    print(f"\n{'='*80}")
    print(f"CALCULATING TEAM OFFENSIVE FACTORS - {year}")
    print(f"{'='*80}\n")
    
    team_factors = []
    
    for team in pbp_data[team_col].unique():
        if pd.isna(team):
            continue
            
        team_plays = pbp_data[pbp_data[team_col] == team].copy()
        
        # Basic stats
        total_plays = len(team_plays)
        rush_plays = team_plays[team_plays['play_type'] == 'run']
        pass_plays = team_plays[team_plays['play_type'] == 'pass']
        
        metrics = {'team': team, 'year': year}
        
        # ===================================================================
        # EXPLOSIVE PLAYS
        # ===================================================================
        # Explosive rush rate (10+ yards)
        explosive_rushes = len(rush_plays[rush_plays['yards_gained'] >= 10])
        metrics['explosive_rush_rate'] = explosive_rushes / len(rush_plays) if len(rush_plays) > 0 else 0
        
        # Explosive pass rate (20+ yards)
        explosive_passes = len(pass_plays[pass_plays['yards_gained'] >= 20])
        metrics['explosive_pass_rate'] = explosive_passes / len(pass_plays) if len(pass_plays) > 0 else 0
        
        # Total explosive play rate
        total_explosive = len(team_plays[team_plays['yards_gained'] >= 10])
        metrics['explosive_play_rate'] = total_explosive / total_plays if total_plays > 0 else 0
        
        # ===================================================================
        # RED ZONE EFFICIENCY
        # ===================================================================
        if 'yardline_100' in team_plays.columns:
            redzone_plays = team_plays[team_plays['yardline_100'] <= 20]
            
            # Red zone rush attempts
            rz_rush_plays = redzone_plays[redzone_plays['play_type'] == 'run']
            metrics['rz_rush_attempts'] = len(rz_rush_plays)
            
            # Red zone TD conversion rate (all plays)
            rz_tds = len(redzone_plays[redzone_plays['touchdown'] == 1])
            rz_drives = redzone_plays['drive'].nunique() if 'drive' in redzone_plays.columns else len(redzone_plays)
            metrics['rz_td_rate'] = rz_tds / rz_drives if rz_drives > 0 else 0
            
            # Red zone rush TD rate
            rz_rush_tds = len(rz_rush_plays[rz_rush_plays['touchdown'] == 1])
            metrics['rz_rush_td_rate'] = rz_rush_tds / len(rz_rush_plays) if len(rz_rush_plays) > 0 else 0
            
            # Goal line (inside 5) rush rate
            goalline_plays = team_plays[team_plays['yardline_100'] <= 5]
            goalline_rush = goalline_plays[goalline_plays['play_type'] == 'run']
            metrics['goalline_rush_rate'] = len(goalline_rush) / len(goalline_plays) if len(goalline_plays) > 0 else 0
        else:
            metrics['rz_rush_attempts'] = 0
            metrics['rz_td_rate'] = 0
            metrics['rz_rush_td_rate'] = 0
            metrics['goalline_rush_rate'] = 0
        
        # ===================================================================
        # PRESSURE & PASS PROTECTION
        # ===================================================================
        if 'qb_hit' in team_plays.columns:
            qb_hits = pass_plays['qb_hit'].sum()
            metrics['qb_hit_rate'] = qb_hits / len(pass_plays) if len(pass_plays) > 0 else 0
        else:
            metrics['qb_hit_rate'] = 0
        
        if 'sack' in team_plays.columns:
            sacks = pass_plays['sack'].sum()
            metrics['sack_rate'] = sacks / len(pass_plays) if len(pass_plays) > 0 else 0
        else:
            metrics['sack_rate'] = 0
        
        # ===================================================================
        # GAME SCRIPT & PACE
        # ===================================================================
        # Run/pass ratio
        metrics['run_rate'] = len(rush_plays) / total_plays if total_plays > 0 else 0
        metrics['pass_rate'] = len(pass_plays) / total_plays if total_plays > 0 else 0
        
        # Plays per game (pace)
        if 'game_id' in team_plays.columns:
            games = team_plays['game_id'].nunique()
            metrics['plays_per_game'] = total_plays / games if games > 0 else 0
            metrics['rush_per_game'] = len(rush_plays) / games if games > 0 else 0
        else:
            metrics['plays_per_game'] = 0
            metrics['rush_per_game'] = 0
        
        # ===================================================================
        # EFFICIENCY METRICS
        # ===================================================================
        # Success rate (different for run vs pass)
        # Run success: 40% of yards on 1st, 60% on 2nd, 100% on 3rd/4th
        def is_successful_run(row):
            if pd.isna(row.get('down')) or pd.isna(row.get('ydstogo')) or pd.isna(row.get('yards_gained')):
                return False
            down = row['down']
            yards_gained = row['yards_gained']
            ydstogo = row['ydstogo']
            
            if down == 1:
                return yards_gained >= ydstogo * 0.4
            elif down == 2:
                return yards_gained >= ydstogo * 0.6
            else:  # 3rd or 4th down
                return yards_gained >= ydstogo
        
        if 'down' in rush_plays.columns and 'ydstogo' in rush_plays.columns:
            successful_rushes = rush_plays.apply(is_successful_run, axis=1).sum()
            metrics['rush_success_rate'] = successful_rushes / len(rush_plays) if len(rush_plays) > 0 else 0
        else:
            metrics['rush_success_rate'] = 0
        
        # EPA (Expected Points Added) metrics
        if 'epa' in team_plays.columns:
            metrics['avg_epa_run'] = rush_plays['epa'].mean()
            metrics['avg_epa_pass'] = pass_plays['epa'].mean()
            metrics['avg_epa_overall'] = team_plays['epa'].mean()
        else:
            metrics['avg_epa_run'] = 0
            metrics['avg_epa_pass'] = 0
            metrics['avg_epa_overall'] = 0
        
        # Yards per play
        metrics['yards_per_play'] = team_plays['yards_gained'].mean() if 'yards_gained' in team_plays.columns else 0
        metrics['yards_per_rush'] = rush_plays['yards_gained'].mean() if len(rush_plays) > 0 and 'yards_gained' in rush_plays.columns else 0
        metrics['yards_per_pass'] = pass_plays['yards_gained'].mean() if len(pass_plays) > 0 and 'yards_gained' in pass_plays.columns else 0
        
        # ===================================================================
        # SCORING METRICS
        # ===================================================================
        if 'touchdown' in team_plays.columns:
            total_tds = team_plays['touchdown'].sum()
            rush_tds = rush_plays['touchdown'].sum() if 'touchdown' in rush_plays.columns else 0
            
            metrics['total_tds'] = total_tds
            metrics['rush_tds'] = rush_tds
            metrics['rush_td_percentage'] = rush_tds / total_tds if total_tds > 0 else 0
        else:
            metrics['total_tds'] = 0
            metrics['rush_tds'] = 0
            metrics['rush_td_percentage'] = 0
        
        # ===================================================================
        # SITUATIONAL FOOTBALL
        # ===================================================================
        if 'score_differential' in team_plays.columns:
            # When leading (positive game script for runs)
            leading_plays = team_plays[team_plays['score_differential'] > 0]
            leading_rushes = leading_plays[leading_plays['play_type'] == 'run']
            metrics['run_rate_when_leading'] = len(leading_rushes) / len(leading_plays) if len(leading_plays) > 0 else 0
            
            # When trailing (negative game script)
            trailing_plays = team_plays[team_plays['score_differential'] < 0]
            trailing_rushes = trailing_plays[trailing_plays['play_type'] == 'run']
            metrics['run_rate_when_trailing'] = len(trailing_rushes) / len(trailing_plays) if len(trailing_plays) > 0 else 0
        else:
            metrics['run_rate_when_leading'] = 0
            metrics['run_rate_when_trailing'] = 0
        
        # Short yardage situations (3rd/4th and short)
        if 'down' in team_plays.columns and 'ydstogo' in team_plays.columns:
            short_yardage = team_plays[(team_plays['down'] >= 3) & (team_plays['ydstogo'] <= 2)]
            short_yardage_rushes = short_yardage[short_yardage['play_type'] == 'run']
            metrics['short_yardage_rush_rate'] = len(short_yardage_rushes) / len(short_yardage) if len(short_yardage) > 0 else 0
        else:
            metrics['short_yardage_rush_rate'] = 0
        
        team_factors.append(metrics)
    
    team_factors_df = pd.DataFrame(team_factors)
    
    print(f"[INFO] Calculated {len(team_factors_df.columns) - 2} team factors for {len(team_factors_df)} teams")
    print(f"[INFO] Sample factors: explosive_rush_rate, rz_td_rate, run_rate, avg_epa_run, etc.\n")
    
    return team_factors_df


def run_team_factors_regression(rb_data, team_factors, year,
                                target='residual',
                                team_col='team',
                                standardize=True,
                                min_sample_size=20):
    """
    Run multivariate regression to identify which team factors drive RB residuals.
    
    Parameters:
    -----------
    rb_data : pd.DataFrame
        RB data with residuals already calculated
    team_factors : pd.DataFrame
        Team-level offensive factors
    year : int
        Year for analysis
    target : str
        Target variable (default: 'residual')
    team_col : str
        Column name for team
    standardize : bool
        Whether to standardize predictors
    min_sample_size : int
        Minimum number of RBs needed for regression
    
    Returns:
    --------
    results : dict
        Dictionary containing regression results, feature importance, predictions
    """
    
    print(f"\n{'='*80}")
    print(f"TEAM FACTORS REGRESSION ANALYSIS - {year}")
    print(f"{'='*80}\n")
    
    # Merge RB data with team factors
    rb_with_factors = rb_data.merge(team_factors, left_on=team_col, right_on='team', how='left')
    
    # Remove rows with missing target
    rb_with_factors = rb_with_factors[rb_with_factors[target].notna()].copy()
    
    print(f"[INFO] Merged dataset: {len(rb_with_factors)} RBs with team factor data")
    
    # Identify predictor columns (all numeric columns from team_factors except 'team' and 'year')
    exclude_cols = ['team', 'year', target, 'residual', 'predicted_fppg', 'fppg', 
                   'clean_name', 'player_name', 'position', 'fantasy_points', 
                   'performance_category', 'residual_pct', 'abs_residual',
                   'good_offense_score', 'rank']
    
    predictor_cols = [col for col in team_factors.columns 
                     if col not in exclude_cols and 
                     col in rb_with_factors.columns and
                     rb_with_factors[col].dtype in ['float64', 'int64', 'float32', 'int32']]
    
    print(f"[INFO] Testing {len(predictor_cols)} team factors as predictors\n")
    
    # Remove predictors with too many missing values
    valid_predictors = []
    for col in predictor_cols:
        non_null_count = rb_with_factors[col].notna().sum()
        if non_null_count >= min_sample_size:
            valid_predictors.append(col)
        else:
            print(f"[SKIP] {col}: only {non_null_count} non-null values (need {min_sample_size})")
    
    predictor_cols = valid_predictors
    print(f"\n[INFO] {len(predictor_cols)} predictors have sufficient data\n")
    
    # Prepare data for regression
    X = rb_with_factors[predictor_cols].copy()
    y = rb_with_factors[target].copy()
    
    # Handle missing values (impute with median)
    for col in X.columns:
        if X[col].isna().any():
            median_val = X[col].median()
            X[col].fillna(median_val, inplace=True)
            print(f"[IMPUTE] {col}: filled {X[col].isna().sum()} missing values with median ({median_val:.3f})")
    
    # Standardize predictors if requested
    scaler = None
    if standardize:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        X_scaled = pd.DataFrame(X_scaled, columns=X.columns, index=X.index)
    else:
        X_scaled = X
    
    # Fit regression model
    model = LinearRegression()
    model.fit(X_scaled, y)
    
    # Make predictions
    y_pred = model.predict(X_scaled)
    rb_with_factors['team_factors_prediction'] = y_pred
    
    # Calculate R²
    r2 = model.score(X_scaled, y)
    
    # Calculate adjusted R²
    n = len(y)
    p = len(predictor_cols)
    adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)
    
    print(f"\n{'='*80}")
    print(f"REGRESSION RESULTS")
    print(f"{'='*80}\n")
    print(f"R² Score:          {r2:.4f}")
    print(f"Adjusted R²:       {adj_r2:.4f}")
    print(f"Sample Size:       {n} RBs")
    print(f"Number of Factors: {p}")
    
    # Create feature importance DataFrame
    feature_importance = pd.DataFrame({
        'factor': predictor_cols,
        'coefficient': model.coef_,
        'abs_coefficient': np.abs(model.coef_)
    }).sort_values('abs_coefficient', ascending=False)
    
    # Add statistical significance (t-tests)
    residuals = y - y_pred
    mse = np.sum(residuals**2) / (n - p - 1)
    
    # Calculate standard errors
    if standardize:
        X_with_intercept = np.column_stack([np.ones(n), X_scaled])
    else:
        X_with_intercept = np.column_stack([np.ones(n), X])
    
    var_coef = mse * np.linalg.inv(X_with_intercept.T @ X_with_intercept).diagonal()
    std_errors = np.sqrt(var_coef[1:])  # Exclude intercept
    
    # Calculate t-statistics and p-values
    t_stats = model.coef_ / std_errors
    p_values = 2 * (1 - stats.t.cdf(np.abs(t_stats), n - p - 1))
    
    feature_importance['std_error'] = std_errors
    feature_importance['t_stat'] = t_stats
    feature_importance['p_value'] = p_values
    feature_importance['significant'] = feature_importance['p_value'] < 0.05
    
    # Print top positive factors (drive positive residuals)
    print(f"\n{'─'*80}")
    print("🟢 TOP 10 FACTORS THAT INCREASE RB RESIDUALS (Overperformance)")
    print(f"{'─'*80}")
    top_positive = feature_importance[feature_importance['coefficient'] > 0].head(10)
    
    for idx, row in top_positive.iterrows():
        sig_marker = "***" if row['p_value'] < 0.001 else "**" if row['p_value'] < 0.01 else "*" if row['p_value'] < 0.05 else ""
        print(f"  {row['factor']:30s} | Coef: {row['coefficient']:+7.3f} | p: {row['p_value']:.4f} {sig_marker}")
    
    # Print top negative factors (drive negative residuals)
    print(f"\n{'─'*80}")
    print("🔴 TOP 10 FACTORS THAT DECREASE RB RESIDUALS (Underperformance)")
    print(f"{'─'*80}")
    top_negative = feature_importance[feature_importance['coefficient'] < 0].head(10)
    
    for idx, row in top_negative.iterrows():
        sig_marker = "***" if row['p_value'] < 0.001 else "**" if row['p_value'] < 0.01 else "*" if row['p_value'] < 0.05 else ""
        print(f"  {row['factor']:30s} | Coef: {row['coefficient']:+7.3f} | p: {row['p_value']:.4f} {sig_marker}")
    
    print(f"\n{'='*80}\n")
    print("Significance: *** p<0.001, ** p<0.01, * p<0.05\n")
    
    # Package results
    results = {
        'model': model,
        'scaler': scaler,
        'r2': r2,
        'adj_r2': adj_r2,
        'feature_importance': feature_importance,
        'rb_data': rb_with_factors,
        'predictor_cols': predictor_cols,
        'y_true': y,
        'y_pred': y_pred,
        'residuals': residuals
    }
    
    return results


def visualize_team_factors(results, year, top_n=10, save_path=None):
    """
    Create visualizations of team factor regression results.
    
    Parameters:
    -----------
    results : dict
        Results dictionary from run_team_factors_regression()
    year : int
        Year for labeling
    top_n : int
        Number of top factors to show
    save_path : str, optional
        Path to save figure
    """
    
    fig = plt.figure(figsize=(20, 12))
    gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
    
    feature_importance = results['feature_importance']
    rb_data = results['rb_data']
    y_true = results['y_true']
    y_pred = results['y_pred']
    
    # ========================================================================
    # PLOT 1: Top Positive Factors (Upper Left)
    # ========================================================================
    ax1 = fig.add_subplot(gs[0, 0])
    
    top_positive = feature_importance[feature_importance['coefficient'] > 0].head(top_n)
    colors = ['green' if sig else 'lightgreen' for sig in top_positive['significant']]
    
    ax1.barh(range(len(top_positive)), top_positive['coefficient'], color=colors, edgecolor='black', linewidth=1)
    ax1.set_yticks(range(len(top_positive)))
    ax1.set_yticklabels(top_positive['factor'], fontsize=10)
    ax1.set_xlabel('Coefficient (Impact on Residual)', fontsize=12, fontweight='bold')
    ax1.set_title(f'{year} - Factors That INCREASE RB Overperformance\n(Green = Significant p<0.05)', 
                 fontsize=14, fontweight='bold')
    ax1.axvline(0, color='black', linestyle='--', linewidth=1)
    ax1.grid(axis='x', alpha=0.3)
    
    # ========================================================================
    # PLOT 2: Top Negative Factors (Upper Right)
    # ========================================================================
    ax2 = fig.add_subplot(gs[0, 1])
    
    top_negative = feature_importance[feature_importance['coefficient'] < 0].head(top_n)
    colors = ['red' if sig else 'lightcoral' for sig in top_negative['significant']]
    
    ax2.barh(range(len(top_negative)), top_negative['coefficient'], color=colors, edgecolor='black', linewidth=1)
    ax2.set_yticks(range(len(top_negative)))
    ax2.set_yticklabels(top_negative['factor'], fontsize=10)
    ax2.set_xlabel('Coefficient (Impact on Residual)', fontsize=12, fontweight='bold')
    ax2.set_title(f'{year} - Factors That DECREASE RB Overperformance\n(Red = Significant p<0.05)', 
                 fontsize=14, fontweight='bold')
    ax2.axvline(0, color='black', linestyle='--', linewidth=1)
    ax2.grid(axis='x', alpha=0.3)
    
    # ========================================================================
    # PLOT 3: Predicted vs Actual Residuals (Middle Left)
    # ========================================================================
    ax3 = fig.add_subplot(gs[1, 0])
    
    ax3.scatter(y_pred, y_true, alpha=0.6, s=100, edgecolors='black', linewidth=0.5)
    ax3.plot([y_pred.min(), y_pred.max()], [y_pred.min(), y_pred.max()], 
            'r--', linewidth=2, label='Perfect Prediction')
    ax3.set_xlabel('Predicted Residual (from Team Factors)', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Actual Residual', fontsize=12, fontweight='bold')
    ax3.set_title(f'{year} - Model Fit: Predicted vs Actual\nR² = {results["r2"]:.3f}', 
                 fontsize=14, fontweight='bold')
    ax3.legend(fontsize=10)
    ax3.grid(alpha=0.3)
    
    # ========================================================================
    # PLOT 4: Feature Importance by Absolute Value (Middle Right)
    # ========================================================================
    ax4 = fig.add_subplot(gs[1, 1])
    
    top_overall = feature_importance.head(top_n)
    colors = ['darkgreen' if coef > 0 else 'darkred' for coef in top_overall['coefficient']]
    
    ax4.barh(range(len(top_overall)), top_overall['abs_coefficient'], color=colors, 
            alpha=0.7, edgecolor='black', linewidth=1)
    ax4.set_yticks(range(len(top_overall)))
    ax4.set_yticklabels(top_overall['factor'], fontsize=10)
    ax4.set_xlabel('Absolute Coefficient', fontsize=12, fontweight='bold')
    ax4.set_title(f'{year} - Most Important Factors Overall\n(Green = Positive, Red = Negative)', 
                 fontsize=14, fontweight='bold')
    ax4.grid(axis='x', alpha=0.3)
    
    # ========================================================================
    # PLOT 5: Residual Distribution (Lower Left)
    # ========================================================================
    ax5 = fig.add_subplot(gs[2, 0])
    
    ax5.hist(y_true, bins=20, alpha=0.7, color='skyblue', edgecolor='black', label='Actual Residuals')
    ax5.axvline(0, color='red', linestyle='--', linewidth=2, label='Zero Residual')
    ax5.axvline(y_true.mean(), color='green', linestyle='--', linewidth=2, label=f'Mean ({y_true.mean():.2f})')
    ax5.set_xlabel('Residual (FPPG)', fontsize=12, fontweight='bold')
    ax5.set_ylabel('Frequency', fontsize=12, fontweight='bold')
    ax5.set_title(f'{year} - Distribution of RB Residuals', fontsize=14, fontweight='bold')
    ax5.legend(fontsize=10)
    ax5.grid(axis='y', alpha=0.3)
    
    # ========================================================================
    # PLOT 6: Summary Statistics Table (Lower Right)
    # ========================================================================
    ax6 = fig.add_subplot(gs[2, 1])
    ax6.axis('off')
    
    # Create summary text
    summary_text = f"""
╔════════════════════════════════════════════════════════════════════╗
║  {year} TEAM FACTORS REGRESSION - SUMMARY STATISTICS                
╠════════════════════════════════════════════════════════════════════╣
║                                                                      
║  Model Performance:                                                  
║    • R² Score:              {results['r2']:.4f}                      
║    • Adjusted R²:           {results['adj_r2']:.4f}                  
║    • Sample Size:           {len(y_true)} RBs                        
║    • Number of Factors:     {len(results['predictor_cols'])}        
║                                                                      
║  Residual Statistics:                                                
║    • Mean Residual:         {y_true.mean():+.3f} FPPG               
║    • Std Dev:               {y_true.std():.3f} FPPG                  
║    • Range:                 {y_true.min():.2f} to {y_true.max():.2f}
║                                                                      
║  Significant Factors:                                                
║    • Positive (p<0.05):     {len(feature_importance[(feature_importance['coefficient'] > 0) & (feature_importance['significant'])])}
║    • Negative (p<0.05):     {len(feature_importance[(feature_importance['coefficient'] < 0) & (feature_importance['significant'])])}
║                                                                      
║  Top 3 Positive Drivers:                                             
"""
    
    top_3_pos = feature_importance[feature_importance['coefficient'] > 0].head(3)
    for idx, row in top_3_pos.iterrows():
        summary_text += f"║    {idx+1}. {row['factor'][:25]:25s} (+{row['coefficient']:.3f})\n"
    
    summary_text += "║                                                                      \n"
    summary_text += "║  Top 3 Negative Drivers:                                             \n"
    
    top_3_neg = feature_importance[feature_importance['coefficient'] < 0].head(3)
    for idx, row in top_3_neg.iterrows():
        summary_text += f"║    {idx+1}. {row['factor'][:25]:25s} ({row['coefficient']:.3f})\n"
    
    summary_text += "║                                                                      \n"
    summary_text += "╚════════════════════════════════════════════════════════════════════╝"
    
    ax6.text(0.05, 0.95, summary_text, transform=ax6.transAxes,
            fontsize=10, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='#f0f0f0', alpha=0.9, 
                     edgecolor='black', linewidth=2))
    
    plt.suptitle(f'{year} RB Residual Analysis - Team Offensive Factors', 
                fontsize=18, fontweight='bold', y=0.995)
    
    # Save figure
    if save_path is None:
        save_path = f'{year}_team_factors_analysis.png'
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.show()
    
    print(f"\n✓ Visualization saved as '{save_path}'")


def identify_rb_friendly_offenses(results, year, threshold_percentile=0.75):
    """
    Identify which teams have "RB-friendly" offenses based on team factors.
    
    Parameters:
    -----------
    results : dict
        Results from run_team_factors_regression()
    year : int
        Year for analysis
    threshold_percentile : float
        Percentile threshold for "RB-friendly" (default: top 25%)
    
    Returns:
    --------
    rb_friendly_teams : pd.DataFrame
        Teams ranked by how RB-friendly their offense is
    """
    
    print(f"\n{'='*80}")
    print(f"IDENTIFYING RB-FRIENDLY OFFENSES - {year}")
    print(f"{'='*80}\n")
    
    rb_data = results['rb_data']
    feature_importance = results['feature_importance']
    
    # Calculate average predicted residual by team (from team factors alone)
    team_residuals = rb_data.groupby('team').agg({
        'team_factors_prediction': 'mean',
        'residual': 'mean',
        'clean_name': 'count'
    }).rename(columns={'clean_name': 'num_rbs'})
    
    team_residuals = team_residuals.sort_values('team_factors_prediction', ascending=False)
    team_residuals['rank'] = range(1, len(team_residuals) + 1)
    
    # Add percentile
    team_residuals['percentile'] = team_residuals['team_factors_prediction'].rank(pct=True)
    
    # Classify teams
    team_residuals['rb_friendly'] = team_residuals['percentile'] >= threshold_percentile
    
    print("🟢 MOST RB-FRIENDLY OFFENSES (Top 25%)")
    print(f"{'─'*80}")
    print(f"{'Rank':<6} {'Team':<6} {'Predicted Residual':>18} {'Actual Residual':>16} {'# RBs':>6}")
    print(f"{'─'*80}")
    
    rb_friendly = team_residuals[team_residuals['rb_friendly']]
    for idx, row in rb_friendly.iterrows():
        print(f"{row['rank']:<6} {idx:<6} {row['team_factors_prediction']:>18.3f} {row['residual']:>16.3f} {int(row['num_rbs']):>6}")
    
    print(f"\n🔴 LEAST RB-FRIENDLY OFFENSES (Bottom 25%)")
    print(f"{'─'*80}")
    print(f"{'Rank':<6} {'Team':<6} {'Predicted Residual':>18} {'Actual Residual':>16} {'# RBs':>6}")
    print(f"{'─'*80}")
    
    rb_unfriendly = team_residuals[~team_residuals['rb_friendly']].tail(int(len(team_residuals) * 0.25))
    for idx, row in rb_unfriendly.iterrows():
        print(f"{row['rank']:<6} {idx:<6} {row['team_factors_prediction']:>18.3f} {row['residual']:>16.3f} {int(row['num_rbs']):>6}")
    
    print(f"\n{'='*80}\n")
    
    return team_residuals


def export_team_factors_analysis(results, year, filename=None):
    """
    Export team factors regression results to CSV.
    
    Parameters:
    -----------
    results : dict
        Results from run_team_factors_regression()
    year : int
        Year for analysis
    filename : str, optional
        Custom filename for export
    """
    
    if filename is None:
        filename = f'{year}_team_factors_regression.csv'
    
    feature_importance = results['feature_importance']
    feature_importance.to_csv(filename, index=False)
    
    print(f"\n✓ Exported feature importance to '{filename}'")
    
    # Also export RB data with predictions
    rb_filename = f'{year}_rb_data_with_team_factors.csv'
    export_cols = ['clean_name', 'team', 'fppg', 'predicted_fppg', 'residual', 
                  'team_factors_prediction', 'performance_category']
    
    if all(col in results['rb_data'].columns for col in export_cols):
        results['rb_data'][export_cols].to_csv(rb_filename, index=False)
        print(f"✓ Exported RB data to '{rb_filename}'")
    
    return filename


# ============================================================================
# CONVENIENCE FUNCTION: Run Full Team Factors Pipeline
# ============================================================================

def run_full_team_factors_analysis(pbp_data, rb_data, year, **kwargs):
    """
    Run complete team factors analysis pipeline.
    
    Parameters:
    -----------
    pbp_data : pd.DataFrame
        Play-by-play data
    rb_data : pd.DataFrame
        RB data with residuals already calculated
    year : int
        Year for analysis
    **kwargs :
        Additional parameters for individual functions
    
    Returns:
    --------
    team_factors : pd.DataFrame
        Calculated team factors
    results : dict
        Regression results
    rb_friendly_teams : pd.DataFrame
        RB-friendly offense rankings
    """
    
    # Step 1: Calculate team factors
    team_factors = calculate_team_factors(pbp_data, year)
    
    # Step 2: Run regression
    results = run_team_factors_regression(rb_data, team_factors, year)
    
    # Step 3: Visualize
    visualize_team_factors(results, year)
    
    # Step 4: Identify RB-friendly offenses
    rb_friendly_teams = identify_rb_friendly_offenses(results, year)
    
    # Step 5: Export
    export_team_factors_analysis(results, year)
    
    return team_factors, results, rb_friendly_teams


if __name__ == "__main__":
    print("Team Factors Residual Analysis Module")
    print("=" * 80)
    print("\nAnalyzes which team-level offensive factors cause RBs to overperform.")
    print("\nMain functions:")
    print("  • calculate_team_factors()          - Extract team metrics from PBP data")
    print("  • run_team_factors_regression()     - Regression to identify key factors")
    print("  • visualize_team_factors()          - Create comprehensive visualizations")
    print("  • identify_rb_friendly_offenses()   - Rank teams by RB-friendliness")
    print("  • run_full_team_factors_analysis()  - Run complete pipeline")