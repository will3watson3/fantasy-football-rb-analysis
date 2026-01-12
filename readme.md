# NFL Fantasy Football RB Analysis: The Workhorse vs Committee Theory

A comprehensive data-driven analysis examining the relationship between NFL team offensive performance and running back fantasy production across the 2022-2024 seasons.

## 🎯 Project Overview

This project investigates a fascinating hypothesis: **The strength of correlation between team offense quality and individual RB fantasy performance varies dramatically by year, potentially reflecting fundamental shifts between "workhorse" and "committee" approaches to running back usage.**

### Key Findings

- **2024**: Strong RB correlation with team offense (r = 0.607) ✅
- **2023**: Weak RB correlation with team offense (r = 0.152) ❌  
- **2022**: Strong RB correlation with team offense (r = 0.607) ✅
- **QBs**: Consistently strong correlation (r = 0.75-0.85) across all years
- **WRs/TEs**: Consistently weak correlation (r = 0.13-0.26) across all years

**The 2023 anomaly suggests teams shifted to more concentrated workload distribution (workhorse RBs), while 2022 and 2024 featured committee approaches where team offense quality mattered more.**

## 📊 Analysis Components

### 1. **Residual Analysis** (`rb_residual_analysis.py`)
Identifies which RBs over/underperformed expectations based on their team's offensive quality.

**Key Outputs:**
- Expected vs actual fantasy performance
- Residual analysis (how far above/below predictions)
- Individual factor breakdown (carries, efficiency, receiving work)
- Performance categorization (overperformer/as expected/underperformer)

### 2. **Team Factors Analysis** (`team_factors_residual_analysis.py`)
Analyzes which team-level offensive characteristics drive RB fantasy overperformance.

**Team Factors Analyzed (~30 metrics):**
- **Explosive plays**: Rush rate, pass rate, overall explosive play frequency
- **Red zone efficiency**: TD conversion rate, rush TD rate, goal line usage
- **Pace & game script**: Plays per game, run rate when leading/trailing
- **Efficiency**: Success rate, EPA per play, yards per play
- **Situational**: Short yardage tendencies, scoring metrics

**Key Outputs:**
- Multivariate regression identifying which factors drive residuals
- Statistical significance testing (p-values)
- Team rankings by "RB-friendliness"
- Year-over-year comparison of key factors

### 3. **Data Pipeline**
- **Fantasy data scraping** from ESPN (passing, rushing, receiving stats)
- **Play-by-play data** processing from NFL datasets
- **Team offense metrics** calculation (EPA, success rate, explosive plays, etc.)
- **Player-team data merging** and filtering

## 📁 Project Structure

```
fantasy-football-analysis/
│
├── notebooks/
│   └── Testing.ipynb              # Main analysis notebook
│
├── src/
│   ├── rb_residual_analysis.py    # Individual RB residual analysis
│   ├── team_factors_residual_analysis.py  # Team-level factor analysis
│   ├── load_data.py               # Play-by-play data loading
│   ├── clean_data.py              # Data cleaning utilities
│   ├── scrape_fantasy.py          # Fantasy stats scraping (ESPN)
│   ├── team_offense_metrics.py    # Team metric calculations
│   └── player_team_map.py         # Player-team mapping utilities
│
├── data/
│   ├── processed/                 # Cleaned datasets
│   └── raw/                       # Original scraped data
│
├── visualizations/                # Generated plots and charts
│
├── requirements.txt               # Python dependencies
├── .gitignore                     # Git ignore file
└── README.md                      # This file
```

## 🚀 Getting Started

### Prerequisites

```bash
Python 3.8+
Jupyter Notebook
```

### Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/fantasy-football-analysis.git
cd fantasy-football-analysis
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Launch Jupyter Notebook:
```bash
jupyter notebook
```

4. Open `notebooks/Testing.ipynb` and run the analysis!

## 📈 Usage Examples

### Basic Residual Analysis

```python
from rb_residual_analysis import run_full_analysis

# Analyze 2024 RBs
rb_data, model, causes = run_full_analysis(
    fantasy_plus_offense,  # Your merged dataset
    year=2024,
    carries_col='carries'
)

# Output:
# - Visualization showing over/underperformers
# - Detailed report with explanations
# - CSV export of residuals
```

### Team Factors Analysis

```python
from team_factors_residual_analysis import run_full_team_factors_analysis

# Identify what team factors drive RB overperformance
team_factors, results, rb_friendly_teams = run_full_team_factors_analysis(
    pbp_clean,          # Play-by-play data
    rb_analysis_2024,   # RB residual data
    year=2024
)

# Output:
# - 6-panel visualization of key factors
# - Multivariate regression results
# - Team rankings by RB-friendliness
# - Statistical significance testing
```

## 🔍 Key Insights

### The 2023 Anomaly

**Why did 2023 show such different patterns?**

Potential explanations under investigation:
1. **Workhorse usage**: More concentrated workloads to elite RBs (CMC, Bijan, Josh Jacobs)
2. **Injury-driven committees**: Key RB injuries forced unexpected usage patterns
3. **Coaching philosophy shifts**: New offensive coordinators changed run game approaches
4. **Game script variations**: Different win/loss patterns affected usage

### Team Factor Discoveries

**Factors that INCREASE RB fantasy overperformance:**
- High explosive rush rate (10+ yard runs)
- Goal line rush usage (inside 5 yards)
- Red zone rush TD rate
- Run-heavy when leading (positive game scripts)

**Factors that DECREASE RB fantasy overperformance:**
- High pass rate offenses
- Poor pass protection (high sack rate)
- Explosive pass rate (ball not going to RBs)

### Practical Applications

1. **Draft Strategy**: Target RBs on teams with high explosive rush rates and goal line usage
2. **Value Identification**: Find RBs who produced on bad offenses (talent > situation)
3. **Avoid Busts**: Stay away from RBs on good offenses who underperformed (role/talent concerns)
4. **Handcuff Prioritization**: Identify RB-friendly offenses where backups have value

## 🛠️ Technologies Used

- **Python 3.10+**
- **Pandas** - Data manipulation
- **NumPy** - Numerical computations
- **Scikit-learn** - Regression modeling
- **Matplotlib/Seaborn** - Visualizations
- **SciPy** - Statistical analysis
- **Requests/BeautifulSoup** - Web scraping

## 📊 Sample Visualizations

### RB Performance vs Team Offense (2024)
*Scatter plot showing correlation between team offensive quality and RB fantasy points, with dot size/color representing carries*

### Residual Analysis
*Identifies top over/underperformers with explanations for performance deviations*

### Team Factor Importance
*Multivariate regression results showing which team characteristics drive RB overperformance*

### RB-Friendly Team Rankings
*Ranked list of teams by predicted RB fantasy value based on offensive factors*

## 🔮 Future Work

- [ ] Add receiving back analysis (pass-catching specialists)
- [ ] Incorporate draft capital and age as factors
- [ ] Build predictive model for 2025 fantasy rankings
- [ ] Add coaching/scheme change impact analysis
- [ ] Integrate injury data to explain committee approaches
- [ ] Create interactive dashboard (Streamlit/Plotly Dash)
- [ ] Expand to WR/TE position analysis
- [ ] Add game-by-game variance analysis
- [ ] Include weekly boom/bust probability modeling

## 📝 Methodology Notes

### Data Sources
- **Play-by-play data**: NFL official datasets via nflfastR
- **Fantasy statistics**: ESPN fantasy football stats
- **Regular season only**: Weeks 1-18 (or 17 for older seasons)

### Statistical Approach
- **Linear regression**: Team offense → Fantasy points
- **Residual calculation**: Actual - Predicted performance
- **Multivariate regression**: Team factors → Residuals
- **Standardization**: All predictors standardized for coefficient comparison
- **Significance testing**: p-values calculated via t-tests
