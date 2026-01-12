import pandas as pd
import requests
import time

def scrape_espn_stats_page(stat_type, season=2024, max_players=500):
    """
    Scrape ESPN stats pages with pagination to get ALL players.
    
    Args:
        stat_type: "passing", "rushing", or "receiving"
        season: year (default 2024)
        max_players: maximum number of players to fetch (None = get all available)
    """
    
    all_data = []
    page = 1
    players_per_page = 50  # ESPN typically shows 50 per page
    
    while True:
        # ESPN stats page URLs with pagination
        if stat_type == "passing":
            url = f"https://www.espn.com/nfl/stats/player/_/season/{season}/seasontype/2/table/passing/sort/passingYards/dir/desc/page/{page}"
        elif stat_type == "rushing":
            url = f"https://www.espn.com/nfl/stats/player/_/stat/rushing/season/{season}/seasontype/2/table/rushing/sort/rushingYards/dir/desc/page/{page}"
        elif stat_type == "receiving":
            url = f"https://www.espn.com/nfl/stats/player/_/stat/receiving/season/{season}/seasontype/2/table/receiving/sort/receivingYards/dir/desc/page/{page}"
        else:
            raise ValueError(f"Invalid stat_type: {stat_type}")
        
        print(f"[ESPN] Scraping {stat_type} page {page}...")
        
        try:
            # Read ALL tables from the page
            tables = pd.read_html(url)
            
            if not tables or len(tables[0]) == 0:
                print(f"[ESPN] No more data on page {page} - stopping")
                break
            
            # ESPN usually has 2 tables: header info (Name, Team, POS) and stats
            if len(tables) >= 2:
                # Combine the two tables side by side
                header_table = tables[0]
                stats_table = tables[1]
                df = pd.concat([header_table, stats_table], axis=1)
            else:
                df = tables[0]
            
            all_data.append(df)
            
            total_so_far = sum(len(d) for d in all_data)
            print(f"[ESPN] Got {len(df)} players from page {page} (total: {total_so_far})")
            
            # Stop if we got fewer players than expected (last page)
            if len(df) < players_per_page:
                print(f"[ESPN] Last page detected (only {len(df)} players)")
                break
            
            # Stop if we hit max_players limit
            if max_players and total_so_far >= max_players:
                print(f"[ESPN] Reached max_players limit ({max_players})")
                break
            
            page += 1
            time.sleep(0.5)  # Be nice to ESPN's servers
            
        except Exception as e:
            print(f"[ESPN] Error on page {page}: {e}")
            print(f"[ESPN] Stopping at {sum(len(d) for d in all_data)} players")
            break
    
    if not all_data:
        return pd.DataFrame()
    
    # Combine all pages
    combined = pd.concat(all_data, ignore_index=True)
    
    # Limit to max_players if specified
    if max_players:
        combined = combined.head(max_players)
    
    print(f"[ESPN] Total {stat_type} players: {len(combined)}")
    return combined

def calculate_fantasy_points_ppr(stats_df, position_type):
    """
    Calculate PPR fantasy points from ESPN stats.
    
    Standard scoring:
    - Passing: 0.04 pts/yd, 4 pts/TD, -2 pts/INT
    - Rushing: 0.1 pts/yd, 6 pts/TD
    - Receiving: 0.1 pts/yd, 6 pts/TD, 1 pt/reception (PPR)
    """
    
    df = stats_df.copy()
    df["fantasy_points"] = 0.0
    
    if position_type == "passing":
        # QB stats: YDS, TD, INT columns
        if 'YDS' in df.columns:
            df["fantasy_points"] += pd.to_numeric(df['YDS'].astype(str).str.replace(',', ''), errors='coerce').fillna(0) * 0.04
        if 'TD' in df.columns:
            df["fantasy_points"] += pd.to_numeric(df['TD'], errors='coerce').fillna(0) * 4
        if 'INT' in df.columns:
            df["fantasy_points"] -= pd.to_numeric(df['INT'], errors='coerce').fillna(0) * 2
    
    elif position_type == "rushing":
        # RB stats: YDS, TD
        if 'YDS' in df.columns:
            df["fantasy_points"] += pd.to_numeric(df['YDS'].astype(str).str.replace(',', ''), errors='coerce').fillna(0) * 0.1
        if 'TD' in df.columns:
            df["fantasy_points"] += pd.to_numeric(df['TD'], errors='coerce').fillna(0) * 6
    
    elif position_type == "receiving":
        # WR/TE stats: REC, YDS, TD
        if 'REC' in df.columns:
            df["fantasy_points"] += pd.to_numeric(df['REC'], errors='coerce').fillna(0) * 1  # PPR
        if 'YDS' in df.columns:
            df["fantasy_points"] += pd.to_numeric(df['YDS'].astype(str).str.replace(',', ''), errors='coerce').fillna(0) * 0.1
        if 'TD' in df.columns:
            df["fantasy_points"] += pd.to_numeric(df['TD'], errors='coerce').fillna(0) * 6
    
    # Calculate FPPG
    if 'GP' in df.columns:
        games = pd.to_numeric(df['GP'], errors='coerce').fillna(17).replace(0, 1)
        df["fppg"] = df["fantasy_points"] / games
    else:
        df["fppg"] = df["fantasy_points"] / 17
    
    return df


def fetch_fantasypros_ppr_overall(season: int):
    """
    Fetch fantasy stats from ESPN web pages.
    Gets ALL available players and COMBINES stats across categories.
    (e.g., Lamar Jackson gets passing + rushing stats combined)
    """
    
    print(f"\n[ESPN] Fetching {season} fantasy stats from ESPN.com...")
    
    # Scrape each stat type
    qb_df = scrape_espn_stats_page("passing", season, max_players=None)
    rb_df = scrape_espn_stats_page("rushing", season, max_players=None)
    wr_te_df = scrape_espn_stats_page("receiving", season, max_players=None)
    
    # Calculate fantasy points for each category
    qb_fantasy = calculate_fantasy_points_ppr(qb_df, "passing")
    rb_fantasy = calculate_fantasy_points_ppr(rb_df, "rushing")
    wr_te_fantasy = calculate_fantasy_points_ppr(wr_te_df, "receiving")
    
    # Extract position from ESPN if available
    if 'POS' in qb_df.columns:
        qb_fantasy['position'] = qb_df['POS']
    else:
        qb_fantasy['position'] = 'QB'
    
    if 'POS' in rb_df.columns:
        rb_fantasy['position'] = rb_df['POS']
    else:
        rb_fantasy['position'] = 'RB'
    
    if 'POS' in wr_te_df.columns:
        wr_te_fantasy['position'] = wr_te_df['POS']
    else:
        wr_te_fantasy['position'] = 'WR'
    
    # Clean player names and extract teams for ALL dataframes
    def clean_player_name(name):
        if pd.isna(name):
            return name
        name_str = str(name)
        teams = ['ARI','ATL','BAL','BUF','CAR','CHI','CIN','CLE','DAL','DEN',
                'DET','GB','HOU','IND','JAX','KC','LAC','LA','LV','MIA',
                'MIN','NE','NO','NYG','NYJ','PHI','PIT','SEA','SF','TB',
                'TEN','WAS']
        
        # Handle multi-team
        if '/' in name_str[-10:]:
            for team in teams:
                if name_str.endswith(team):
                    remaining = name_str[:-len(team)]
                    if '/' in remaining[-5:]:
                        for team2 in teams:
                            if remaining.endswith('/' + team2):
                                return remaining[:-(len(team2)+1)].strip()
        
        # Single team
        for team in teams:
            if name_str.endswith(team):
                return name_str[:-len(team)].strip()
        
        return name_str
    
    def extract_team(name):
        if pd.isna(name):
            return None
        name_str = str(name)
        teams = ['ARI','ATL','BAL','BUF','CAR','CHI','CIN','CLE','DAL','DEN',
                'DET','GB','HOU','IND','JAX','KC','LAC','LA','LV','MIA',
                'MIN','NE','NO','NYG','NYJ','PHI','PIT','SEA','SF','TB',
                'TEN','WAS']
        
        # Multi-team first
        if '/' in name_str[-10:]:
            for team in teams:
                if '/' + team in name_str[-10:]:
                    for team2 in teams:
                        if team2 + '/' in name_str[-10:]:
                            return team2
        
        # Single team
        for team in teams:
            if name_str.endswith(team):
                return team
        
        return None
    
    # Apply cleaning to all three dataframes
    for df in [qb_fantasy, rb_fantasy, wr_te_fantasy]:
        if 'Name' in df.columns:
            if 'Team' in df.columns and not df['Team'].isna().all():
                df['team'] = df['Team']
            else:
                df['team'] = df['Name'].apply(extract_team)
            
            df['clean_name'] = df['Name'].apply(clean_player_name)
            df['player_name'] = df['clean_name']
    
    # Combine all three dataframes
    all_data = pd.concat([qb_fantasy, rb_fantasy, wr_te_fantasy], ignore_index=True)
    
    print(f"\n[ESPN] Before aggregation: {len(all_data)} entries")
    
    # AGGREGATE stats for players appearing in multiple categories
    # Group by player name and position, sum fantasy points, average fppg
    aggregated = all_data.groupby(['clean_name', 'position', 'team']).agg({
        'fantasy_points': 'sum',  # Sum all fantasy points across categories
        'fppg': 'sum',            # Sum fppg as well (they're additive)
    }).reset_index()
    
    aggregated['season'] = season
    aggregated['player_name'] = aggregated['clean_name']
    
    print(f"[ESPN] After aggregation: {len(aggregated)} unique players")
    
    # Sort by total fantasy points and rank
    aggregated = aggregated.sort_values("fantasy_points", ascending=False).reset_index(drop=True)
    aggregated["rank"] = range(1, len(aggregated) + 1)
    
    # Final columns
    final_cols = ["season", "rank", "player_name", "clean_name", "position", "team", "fantasy_points", "fppg"]
    existing_cols = [c for c in final_cols if c in aggregated.columns]
    result = aggregated[existing_cols]
    
    print(f"\n[ESPN] Final: {len(result)} fantasy players")
    print(f"Position breakdown:")
    print(result['position'].value_counts())
    
    return result