import pandas as pd
import numpy as np

def clock_to_seconds(t):
    """Convert game clock 'MM:SS' → seconds remaining."""
    if pd.isna(t):
        return np.nan
    try:
        m, s = t.split(":")
        return int(m) * 60 + int(s)
    except:
        return np.nan

def build_team_offense_metrics(pbp):
    """
    Build comprehensive team offense metrics from play-by-play data.
    Returns a DataFrame with one row per team per season.
    """
    df = pbp.copy()
    
    # Fill NA values for all binary columns that will be converted to int
    binary_cols = ['interception', 'fumble_lost', 'first_down', 'touchdown', 
                   'success', 'sack', 'qb_hit']
    for col in binary_cols:
        if col in df.columns:
            df[col] = df[col].fillna(0)
    
    # Fill NA values for numeric columns used in comparisons
    numeric_cols = ['yards_gained', 'yardline_100', 'epa']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = df[col].fillna(0)
    
    # Fill NA for play_type and down
    if 'play_type' in df.columns:
        df['play_type'] = df['play_type'].fillna('unknown')
    if 'down' in df.columns:
        df['down'] = df['down'].fillna(0)
    
    # Initialize metrics dictionary
    metrics = {}
    
    # EPA per play
    metrics["epa_per_play"] = df.groupby(["season", "posteam"])["epa"].mean()
    
    # Success rate
    metrics["success_rate"] = df.groupby(["season", "posteam"])["success"].mean()
    
    # Explosive play rate (plays >= 20 yards)
    df["explosive"] = ((df["yards_gained"] >= 20).fillna(False)).astype(int)
    metrics["explosive_rate"] = df.groupby(["season", "posteam"])["explosive"].mean()
    
    # Pass rate
    df["is_pass"] = ((df["play_type"] == "pass").fillna(False)).astype(int)
    metrics["pass_rate"] = df.groupby(["season", "posteam"])["is_pass"].mean()
    
    # Red zone efficiency (inside 20 yard line)
    rz = df[df["yardline_100"] <= 20].copy()
    metrics["redzone_td_rate"] = (rz["touchdown"] == 1).groupby([rz["season"], rz["posteam"]]).mean()
    metrics["redzone_success_rate"] = rz.groupby(["season", "posteam"])["success"].mean()
    
    # Passing efficiency
    passes = df[df["play_type"] == "pass"].copy()
    metrics["epa_per_dropback"] = passes.groupby(["season", "posteam"])["epa"].mean()
    
    # Rushing efficiency
    rushes = df[df["play_type"] == "run"].copy()
    metrics["epa_per_rush"] = rushes.groupby(["season", "posteam"])["epa"].mean()
    
    # Goal line efficiency (inside 5 yard line)
    gl = df[df["yardline_100"] <= 5].copy()
    metrics["goal_line_td_rate"] = (gl["touchdown"] == 1).groupby([gl["season"], gl["posteam"]]).mean()
    
    # TURNOVERS
    df["turnover"] = (((df["interception"] == 1) | (df["fumble_lost"] == 1)).fillna(False)).astype(int)
    turns = df.groupby(["season", "posteam", "game_id"])["turnover"].sum()
    metrics["turnovers_per_game"] = turns.groupby(["season", "posteam"]).mean()
    
    # POINTS AND YARDS PER DRIVE
    df["fixed_drive"] = df["fixed_drive"].fillna(0).astype(int)
    drive_stats = df.groupby(["season", "posteam", "game_id", "fixed_drive"]).agg({
        "posteam_score_post": "last",
        "posteam_score": "first",
        "yards_gained": "sum"
    })
    drive_stats["points"] = drive_stats["posteam_score_post"] - drive_stats["posteam_score"]
    metrics["points_per_drive"] = drive_stats["points"].groupby(["season", "posteam"]).mean()
    metrics["yards_per_drive"] = drive_stats["yards_gained"].groupby(["season", "posteam"]).mean()
    
    # PLAYS PER GAME
    plays_per_game = df.groupby(["season", "posteam", "game_id"])["play_id"].count()
    metrics["plays_per_game"] = plays_per_game.groupby(["season", "posteam"]).mean()
    
    # DRIVE SUCCESS RATE
    df["d_success"] = (((df["first_down"] == 1) | (df["touchdown"] == 1)).fillna(False)).astype(int)
    drive_success = df.groupby(["season", "posteam", "game_id", "fixed_drive"])["d_success"].max()
    metrics["drive_success_rate"] = drive_success.groupby(["season", "posteam"]).mean()
    
    # Early down success (1st and 2nd down)
    early_downs = df[df["down"].isin([1, 2])].copy()
    metrics["early_down_success_rate"] = early_downs.groupby(["season", "posteam"])["success"].mean()
    
    # SACK AND PRESSURE RATES
    metrics["sack_rate"] = passes.groupby(["season", "posteam"])["sack"].mean()
    metrics["pressure_rate"] = passes.groupby(["season", "posteam"])["qb_hit"].mean()
    
    # Yards before catch (rushing)
    if "run_gap" in rushes.columns:
        metrics["run_ybc"] = rushes.groupby(["season", "posteam"])["yards_gained"].mean()
    
    # Combine all metrics
    metrics = pd.DataFrame(metrics)
    
    # Create composite "good offense score" with your preferred weights
    metrics["good_offense_score"] = (
        0.35 * metrics["epa_per_play"].fillna(0)
        + 0.20 * metrics["success_rate"].fillna(0)
        + 0.10 * metrics["epa_per_dropback"].fillna(0)
        + 0.10 * metrics["points_per_drive"].fillna(0)
        + 0.07 * metrics["drive_success_rate"].fillna(0)
        + 0.05 * metrics["explosive_rate"].fillna(0)
        + 0.04 * metrics["redzone_td_rate"].fillna(0)
        + 0.03 * metrics["epa_per_rush"].fillna(0)
        + 0.03 * metrics["early_down_success_rate"].fillna(0)
        + 0.02 * metrics["goal_line_td_rate"].fillna(0)
        + 0.01 * metrics["yards_per_drive"].fillna(0)
        + 0.01 * metrics["plays_per_game"].fillna(0)
        + 0.01 * metrics["pass_rate"].fillna(0)
        - 0.03 * metrics["sack_rate"].fillna(0)
        - 0.02 * metrics["pressure_rate"].fillna(0)
        - 0.04 * metrics["turnovers_per_game"].fillna(0)
    )
    
    return metrics.reset_index()