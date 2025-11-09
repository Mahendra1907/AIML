"""
Cricket Match Data Generator
Generates synthetic historical cricket match data for training ML models
"""

import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

# Cricket teams
TEAMS = [
    'India', 'Australia', 'England', 'South Africa', 'New Zealand',
    'Pakistan', 'Sri Lanka', 'West Indies', 'Bangladesh', 'Afghanistan'
]

# Venues
VENUES = [
    'Wankhede Stadium', 'MCG', 'Lord\'s', 'Eden Gardens', 'SCG',
    'The Oval', 'Newlands', 'Galle International Stadium', 'Sabina Park',
    'Sher-e-Bangla National Stadium', 'Dubai International Stadium',
    'Brabourne Stadium', 'Adelaide Oval', 'Headingley', 'Centurion'
]

# Match formats with typical score ranges
FORMAT_RANGES = {
    'T20': {'min_score': 100, 'max_score': 250, 'overs': 20},
    'ODI': {'min_score': 150, 'max_score': 400, 'overs': 50},
    'Test': {'min_score': 200, 'max_score': 600, 'overs': 90}
}

def generate_cricket_data(num_matches=5000, format_type='T20'):
    """
    Generate synthetic cricket match data
    """
    data = []
    
    format_info = FORMAT_RANGES[format_type]
    total_overs = format_info['overs']
    
    for _ in range(num_matches):
        # Random teams (ensure different)
        batting_team, bowling_team = random.sample(TEAMS, 2)
        venue = random.choice(VENUES)
        
        # Generate final score based on format
        if format_type == 'T20':
            final_score = np.random.normal(160, 30)
            final_score = max(100, min(250, int(final_score)))
        elif format_type == 'ODI':
            final_score = np.random.normal(280, 50)
            final_score = max(150, min(400, int(final_score)))
        else:  # Test
            final_score = np.random.normal(350, 80)
            final_score = max(200, min(600, int(final_score)))
        
        # Simulate match progression
        # At different stages of the match, generate current stats
        for stage in [0.25, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
            overs_completed = int(total_overs * stage)
            
            # Calculate expected score at this stage
            # Use a non-linear progression (faster scoring in middle overs for T20/ODI)
            if format_type == 'T20':
                progression_factor = stage ** 1.1  # Slightly faster early on
            elif format_type == 'ODI':
                progression_factor = stage ** 1.05
            else:  # Test
                progression_factor = stage ** 0.98  # More linear for tests
            
            current_score = int(final_score * progression_factor * np.random.uniform(0.85, 1.15))
            current_score = max(10, min(final_score, current_score))
            
            # Wickets fallen (more likely as match progresses)
            if format_type == 'Test':
                max_wickets = 10
                wickets_fallen = min(10, int(np.random.exponential(10 * stage * 0.3)))
            else:
                wickets_fallen = min(10, int(np.random.exponential(10 * stage * 0.5)))
            
            # Runs in last 5 overs (depends on format and stage)
            if overs_completed >= 5:
                if format_type == 'T20':
                    runs_last_5 = np.random.normal(40, 10)
                elif format_type == 'ODI':
                    runs_last_5 = np.random.normal(25, 8)
                else:
                    runs_last_5 = np.random.normal(15, 5)
                runs_last_5 = max(0, int(runs_last_5))
            else:
                runs_last_5 = current_score
            
            # Wickets in last 5 overs
            if overs_completed >= 5:
                wickets_last_5 = np.random.poisson(0.5)
            else:
                wickets_last_5 = wickets_fallen
            
            # Strike rate (runs per 100 balls)
            if overs_completed > 0:
                strike_rate = (current_score / (overs_completed * 6)) * 100
            else:
                strike_rate = 100
            
            # Bowler economy (runs per over)
            if overs_completed > 0:
                economy = current_score / overs_completed
            else:
                economy = 6.0
            
            # Weather conditions
            weather = random.choice(['Clear', 'Overcast', 'Humid', 'Windy'])
            
            # Pitch type
            pitch_type = random.choice(['Flat', 'Green', 'Dry', 'Dusty', 'Slow'])
            
            # Ground size (small, medium, large)
            ground_size = random.choice(['Small', 'Medium', 'Large'])
            
            data.append({
                'match_format': format_type,
                'batting_team': batting_team,
                'bowling_team': bowling_team,
                'venue': venue,
                'current_score': current_score,
                'overs_completed': overs_completed,
                'wickets_fallen': wickets_fallen,
                'runs_in_last_5_overs': runs_last_5,
                'wickets_in_last_5_overs': wickets_last_5,
                'strike_rate': round(strike_rate, 2),
                'bowler_economy': round(economy, 2),
                'weather_conditions': weather,
                'pitch_type': pitch_type,
                'ground_size': ground_size,
                'final_score': final_score
            })
    
    return pd.DataFrame(data)

def generate_all_formats():
    """Generate data for all three formats"""
    print("Generating T20 data...")
    t20_data = generate_cricket_data(num_matches=2000, format_type='T20')
    
    print("Generating ODI data...")
    odi_data = generate_cricket_data(num_matches=2000, format_type='ODI')
    
    print("Generating Test data...")
    test_data = generate_cricket_data(num_matches=1500, format_type='Test')
    
    # Combine all data
    all_data = pd.concat([t20_data, odi_data, test_data], ignore_index=True)
    
    return all_data

if __name__ == "__main__":
    print("Generating cricket match data...")
    df = generate_all_formats()
    
    # Save to CSV
    df.to_csv('cricket_data.csv', index=False)
    print(f"Generated {len(df)} records")
    print(f"Saved to cricket_data.csv")
    print("\nData preview:")
    print(df.head())
    print("\nData statistics:")
    print(df.describe())

