import pandas as pd
def clean_pbp_data(df):
    """
    Clean play-by-play data for fantasy analysis.
    """
    
    
    print(f"[CLEAN] Starting with {len(df):,} plays")
    if 'season_type' in df.columns:
        df = df[df['season_type'] == 'REG'].copy()
        print(f"[CLEAN] After filtering to regular season: {len(df):,} plays")
        
    # 1. Keep only real offensive plays (run/pass)
    offensive_plays = df[
        df['play_type'].isin(['run', 'pass'])
    ].copy()
    print(f"[CLEAN] After filtering to run/pass: {len(offensive_plays):,} plays")
    
    # 2. Remove plays with missing team (these are invalid)
    offensive_plays = offensive_plays[
        offensive_plays['posteam'].notna()
    ]
    print(f"[CLEAN] After removing missing posteam: {len(offensive_plays):,} plays")
    
    # 3. Remove plays with missing crucial data
    offensive_plays = offensive_plays.dropna(subset=[
        'yards_gained', 
        'epa',
        'success'
    ])
    print(f"[CLEAN] After removing missing yards/epa: {len(offensive_plays):,} plays")
    
    # 4. Remove QB kneels and spikes (if columns exist)
    if 'qb_kneel' in offensive_plays.columns:
        offensive_plays = offensive_plays[
            (offensive_plays['qb_kneel'].fillna(0) != 1)
        ]
    if 'qb_spike' in offensive_plays.columns:
        offensive_plays = offensive_plays[
            (offensive_plays['qb_spike'].fillna(0) != 1)
        ]
    print(f"[CLEAN] After removing kneels/spikes: {len(offensive_plays):,} plays")
    
    # 5. Remove aborted plays (if column exists)
    if 'aborted_play' in offensive_plays.columns:
        offensive_plays = offensive_plays[
            (offensive_plays['aborted_play'].fillna(0) != 1)
        ]
        print(f"[CLEAN] After removing aborted plays: {len(offensive_plays):,} plays")
    
    print(f"[CLEAN] ✓ Final dataset: {len(offensive_plays):,} plays ({len(offensive_plays)/len(df)*100:.1f}% retained)\n")
    
    return offensive_plays


def split_by_position(df):
    """
    Split plays into position-specific dataframes.
    
    Returns:
        qb_df, rb_df, receiver_df
    """
    
    print("[POSITION] Splitting plays by position...\n")
    
    # QB plays (passing)
    qb_df = df[df['pass_attempt'] == 1].copy()
    qb_df['player_id'] = qb_df['passer_player_id']
    qb_df['player_name'] = qb_df['passer_player_name']
    qb_df['position'] = 'QB'
    
    # Remove QB plays where passer is unknown
    qb_df = qb_df[qb_df['player_id'].notna()]
    
    print(f"[QB] {len(qb_df):,} passing plays")
    print(f"[QB] {qb_df['player_id'].nunique()} unique QBs")
    
    # RB plays (rushing)
    rb_df = df[df['rush_attempt'] == 1].copy()
    rb_df['player_id'] = rb_df['rusher_player_id']
    rb_df['player_name'] = rb_df['rusher_player_name']
    rb_df['position'] = 'RB'
    
    # Remove plays where rusher is unknown
    rb_df = rb_df[rb_df['player_id'].notna()]
    
    # Filter out QB rushes (QBs show up as rushers on scrambles)
    # Keep only if rusher is NOT in the QB list
    qb_ids = set(qb_df['player_id'].unique())
    rb_df = rb_df[~rb_df['player_id'].isin(qb_ids)]
    
    print(f"[RB] {len(rb_df):,} rushing plays")
    print(f"[RB] {rb_df['player_id'].nunique()} unique RBs")
    
    # Receiver plays (receiving)
    receiver_df = df[
        (df['pass_attempt'] == 1) & 
        (df['complete_pass'] == 1)  # Only completed passes count
    ].copy()
    receiver_df['player_id'] = receiver_df['receiver_player_id']
    receiver_df['player_name'] = receiver_df['receiver_player_name']
    receiver_df['position'] = 'RECEIVER'  # WR/TE combined for now
    
    # Remove plays where receiver is unknown
    receiver_df = receiver_df[receiver_df['player_id'].notna()]
    
    print(f"[RECEIVER] {len(receiver_df):,} receptions")
    print(f"[RECEIVER] {receiver_df['player_id'].nunique()} unique receivers")
    
    print(f"\n[POSITION] ✓ Split complete\n")
    
    return qb_df, rb_df, receiver_df



