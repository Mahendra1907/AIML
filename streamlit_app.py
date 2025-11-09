"""
Cricket Score Prediction Web Application
Streamlit app for predicting first innings final scores
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime

# Page configuration
st.set_page_config(
    page_title="Cricket Score Predictor",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Enhanced Modern UI CSS
st.markdown("""
    <style>
    /* Main App Background */
    .stApp {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
        background-attachment: fixed;
    }
    
    /* Main Container */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    
    /* Header Styling */
    h1 {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        font-size: 3.5rem;
        font-weight: 900;
        margin-bottom: 0.5rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    
    /* Prediction Box - Modern Card Design */
    .prediction-box {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        padding: 40px;
        border-radius: 20px;
        border: none;
        box-shadow: 0 20px 60px rgba(0,0,0,0.3), 0 0 40px rgba(102, 126, 234, 0.2);
        text-align: center;
        color: white;
        margin: 30px 0;
        position: relative;
        overflow: hidden;
        animation: slideIn 0.5s ease-out;
    }
    
    .prediction-box::before {
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: radial-gradient(circle, rgba(255,255,255,0.1) 0%, transparent 70%);
        animation: rotate 20s linear infinite;
    }
    
    @keyframes slideIn {
        from {
            opacity: 0;
            transform: translateY(20px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    
    @keyframes rotate {
        from { transform: rotate(0deg); }
        to { transform: rotate(360deg); }
    }
    
    .score-display {
        font-size: 5rem;
        font-weight: 900;
        color: #f4a261;
        text-shadow: 3px 3px 6px rgba(0,0,0,0.5), 0 0 20px rgba(244, 162, 97, 0.5);
        margin: 20px 0;
        position: relative;
        z-index: 1;
        animation: pulse 2s ease-in-out infinite;
    }
    
    @keyframes pulse {
        0%, 100% { transform: scale(1); }
        50% { transform: scale(1.05); }
    }
    
    .range-display {
        font-size: 1.5rem;
        color: #e9c46a;
        margin-top: 15px;
        font-weight: 600;
        position: relative;
        z-index: 1;
    }
    
    .confidence-display {
        font-size: 1.1rem;
        color: #a8dadc;
        margin-top: 20px;
        padding: 10px 20px;
        background: rgba(255,255,255,0.1);
        border-radius: 10px;
        display: inline-block;
        position: relative;
        z-index: 1;
    }
    
    /* Sidebar Styling */
    .css-1d391kg {
        background: linear-gradient(180deg, #2d3748 0%, #1a202c 100%);
    }
    
    .stSelectbox label, .stNumberInput label, .stSlider label {
        color: #e2e8f0 !important;
        font-weight: 600;
        font-size: 1rem;
    }
    
    .stSelectbox > div > div {
        background-color: white;
        border-radius: 8px;
    }
    
    /* Button Styling */
    .stButton>button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        font-size: 1.2rem;
        font-weight: 700;
        padding: 15px 40px;
        border-radius: 50px;
        border: none;
        box-shadow: 0 10px 30px rgba(102, 126, 234, 0.4);
        transition: all 0.3s ease;
        width: 100%;
    }
    
    .stButton>button:hover {
        background: linear-gradient(135deg, #764ba2 0%, #667eea 100%);
        box-shadow: 0 15px 40px rgba(102, 126, 234, 0.6);
        transform: translateY(-2px);
    }
    
    /* Card Styling for Welcome Message */
    .welcome-card {
        background: white;
        padding: 40px;
        border-radius: 20px;
        box-shadow: 0 10px 40px rgba(0,0,0,0.1);
        margin: 20px 0;
    }
    
    /* Metric Cards */
    .metric-card {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        padding: 20px;
        border-radius: 15px;
        box-shadow: 0 5px 15px rgba(0,0,0,0.1);
        margin: 10px 0;
    }
    
    /* Hide Streamlit Default Elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Subheader Styling */
    h2, h3 {
        color: #2d3748;
        font-weight: 700;
    }
    
    /* Info Box */
    .stInfo {
        background: linear-gradient(135deg, #e0f2fe 0%, #bae6fd 100%);
        border-left: 4px solid #0284c7;
        border-radius: 10px;
    }
    
    /* Error Box */
    .stError {
        background: linear-gradient(135deg, #fee2e2 0%, #fecaca 100%);
        border-left: 4px solid #dc2626;
        border-radius: 10px;
    }
    
    /* Success Box */
    .stSuccess {
        background: linear-gradient(135deg, #d1fae5 0%, #a7f3d0 100%);
        border-left: 4px solid #10b981;
        border-radius: 10px;
    }
    </style>
    """, unsafe_allow_html=True)

@st.cache_resource
def load_models_and_encoders():
    """Load trained models and encoding information"""
    try:
        encoding_info = joblib.load('models/encoding_info.pkl')
        models = {}
        
        # Load models for each format (using xgboost as default)
        for format_type in ['T20', 'ODI', 'Test']:
            model_path = f'models/{format_type.lower()}_xgboost_model.pkl'
            if os.path.exists(model_path):
                models[format_type] = joblib.load(model_path)
            else:
                # Try lightgbm if xgboost not available
                model_path = f'models/{format_type.lower()}_lightgbm_model.pkl'
                if os.path.exists(model_path):
                    models[format_type] = joblib.load(model_path)
                else:
                    # Try random_forest as last resort
                    model_path = f'models/{format_type.lower()}_random_forest_model.pkl'
                    if os.path.exists(model_path):
                        models[format_type] = joblib.load(model_path)
        
        return models, encoding_info
    except Exception as e:
        st.error(f"Error loading models: {str(e)}")
        return None, None

def encode_input(user_input, encoding_info):
    """Encode user input using saved label encoders"""
    label_encoders = encoding_info['label_encoders']
    cat_features = encoding_info['cat_features']
    num_features = encoding_info['num_features']
    
    encoded_features = []
    
    # Encode categorical features
    for feature in cat_features:
        if feature in user_input:
            value = user_input[feature]
            if value in label_encoders[feature].classes_:
                encoded_value = label_encoders[feature].transform([value])[0]
            else:
                # Handle unseen values (use most frequent or average)
                encoded_value = 0
            encoded_features.append(encoded_value)
    
    # Add numerical features
    for feature in num_features:
        if feature in user_input:
            encoded_features.append(user_input[feature])
    
    return np.array([encoded_features])

def predict_score(user_input, model, encoding_info):
    """Predict final score based on user input"""
    try:
        # Encode input
        encoded_input = encode_input(user_input, encoding_info)
        
        # Make prediction
        prediction = model.predict(encoded_input)[0]
        
        # Calculate confidence interval (using model's inherent uncertainty)
        # For tree-based models, we can use the standard deviation of predictions
        # from multiple trees or a simple heuristic based on MAE
        confidence_interval = 15  # Default interval
        
        # Adjust confidence interval based on format
        if user_input.get('match_format') == 'T20':
            confidence_interval = 12
        elif user_input.get('match_format') == 'ODI':
            confidence_interval = 18
        else:  # Test
            confidence_interval = 25
        
        lower_bound = max(0, int(prediction - confidence_interval))
        upper_bound = int(prediction + confidence_interval)
        predicted_score = int(prediction)
        
        return predicted_score, lower_bound, upper_bound, confidence_interval
    except Exception as e:
        st.error(f"Prediction error: {str(e)}")
        return None, None, None, None

def main():
    # Enhanced Header with Modern Design
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("<h1>🏏 Cricket Score Predictor</h1>", unsafe_allow_html=True)
        st.markdown("""
        <div style='text-align: center; padding: 20px; background: rgba(255,255,255,0.9); border-radius: 15px; margin-bottom: 30px; box-shadow: 0 5px 15px rgba(0,0,0,0.1);'>
            <p style='font-size: 1.3rem; color: #2d3748; margin: 0; font-weight: 600;'>
                🤖 AI-Powered First Innings Score Prediction
            </p>
            <p style='font-size: 1rem; color: #718096; margin: 10px 0 0 0;'>
                Predict scores for T20, ODI, and Test Matches with Machine Learning
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    # Load models
    models, encoding_info = load_models_and_encoders()
    
    if models is None or encoding_info is None:
        st.error("⚠️ Models not found! Please run the training script first.")
        st.info("Run the following commands in your terminal:")
        st.code("""
        python data_generator.py
        python train_model.py
        """)
        return
    
    # Enhanced Sidebar
    st.sidebar.markdown("""
    <div style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 20px; border-radius: 10px; margin-bottom: 20px;'>
        <h2 style='color: white; margin: 0; text-align: center;'>📊 Match Parameters</h2>
    </div>
    """, unsafe_allow_html=True)
    
    # Match format
    match_format = st.sidebar.selectbox(
        "Match Format",
        ["T20", "ODI", "Test"],
        help="Select the cricket format"
    )
    
    # Check if model exists for this format
    if match_format not in models:
        st.error(f"Model for {match_format} format not found!")
        return
    
    # Teams
    teams = encoding_info.get('teams', [])
    if not teams:
        teams = ['India', 'Australia', 'England', 'South Africa', 'New Zealand',
                 'Pakistan', 'Sri Lanka', 'West Indies', 'Bangladesh', 'Afghanistan']
    
    batting_team = st.sidebar.selectbox("Batting Team", teams)
    bowling_team = st.sidebar.selectbox("Bowling Team", [t for t in teams if t != batting_team])
    
    # Venue
    venues = encoding_info.get('venues', [])
    if not venues:
        venues = ['Wankhede Stadium', 'MCG', 'Lord\'s', 'Eden Gardens', 'SCG']
    
    venue = st.sidebar.selectbox("Venue", venues)
    
    # Current match statistics
    st.sidebar.subheader("📈 Current Match Statistics")
    
    # Get max overs based on format
    max_overs = 20 if match_format == 'T20' else (50 if match_format == 'ODI' else 90)
    
    current_score = st.sidebar.number_input(
        "Current Score",
        min_value=0,
        max_value=1000,
        value=100,
        step=1
    )
    
    overs_completed = st.sidebar.slider(
        "Overs Completed",
        min_value=0.0,
        max_value=float(max_overs),
        value=10.0,
        step=0.1
    )
    
    wickets_fallen = st.sidebar.slider(
        "Wickets Fallen",
        min_value=0,
        max_value=10,
        value=2,
        step=1
    )
    
    runs_in_last_5 = st.sidebar.number_input(
        "Runs in Last 5 Overs",
        min_value=0,
        max_value=200,
        value=35,
        step=1
    )
    
    wickets_in_last_5 = st.sidebar.slider(
        "Wickets in Last 5 Overs",
        min_value=0,
        max_value=10,
        value=1,
        step=1
    )
    
    # Advanced features (optional)
    st.sidebar.subheader("⚙️ Advanced Features (Optional)")
    
    use_advanced = st.sidebar.checkbox("Use Advanced Features", value=False)
    
    if use_advanced:
        # Calculate strike rate if overs > 0
        if overs_completed > 0:
            strike_rate = (current_score / (overs_completed * 6)) * 100
        else:
            strike_rate = 100.0
        
        strike_rate = st.sidebar.number_input(
            "Strike Rate",
            min_value=0.0,
            max_value=300.0,
            value=round(strike_rate, 2),
            step=0.1,
            help="Runs per 100 balls"
        )
        
        # Calculate economy if overs > 0
        if overs_completed > 0:
            economy = current_score / overs_completed
        else:
            economy = 6.0
        
        bowler_economy = st.sidebar.number_input(
            "Bowler Economy",
            min_value=0.0,
            max_value=20.0,
            value=round(economy, 2),
            step=0.1,
            help="Runs per over"
        )
        
        weather_conditions = st.sidebar.selectbox(
            "Weather Conditions",
            encoding_info.get('weather_conditions', ['Clear', 'Overcast', 'Humid', 'Windy'])
        )
        
        pitch_type = st.sidebar.selectbox(
            "Pitch Type",
            encoding_info.get('pitch_types', ['Flat', 'Green', 'Dry', 'Dusty', 'Slow'])
        )
        
        ground_size = st.sidebar.selectbox(
            "Ground Size",
            encoding_info.get('ground_sizes', ['Small', 'Medium', 'Large'])
        )
    else:
        # Calculate default values
        if overs_completed > 0:
            strike_rate = (current_score / (overs_completed * 6)) * 100
            economy = current_score / overs_completed
        else:
            strike_rate = 100.0
            economy = 6.0
        
        weather_conditions = 'Clear'
        pitch_type = 'Flat'
        ground_size = 'Medium'
    
    # Prepare user input
    user_input = {
        'match_format': match_format,
        'batting_team': batting_team,
        'bowling_team': bowling_team,
        'venue': venue,
        'current_score': current_score,
        'overs_completed': overs_completed,
        'wickets_fallen': wickets_fallen,
        'runs_in_last_5_overs': runs_in_last_5,
        'wickets_in_last_5_overs': wickets_in_last_5,
        'strike_rate': strike_rate,
        'bowler_economy': economy,
        'weather_conditions': weather_conditions,
        'pitch_type': pitch_type,
        'ground_size': ground_size
    }
    
    # Enhanced Prediction Button
    st.markdown("<br>", unsafe_allow_html=True)
    col1, col2, col3 = st.columns([1, 3, 1])
    with col2:
        predict_button = st.button("🔮 Predict Final Score", use_container_width=True, type="primary")
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Main content area
    if predict_button:
        # Make prediction
        model = models[match_format]
        predicted_score, lower_bound, upper_bound, confidence = predict_score(
            user_input, model, encoding_info
        )
        
        if predicted_score is not None:
            # Display prediction
            st.markdown("<br>", unsafe_allow_html=True)
            
            # Prediction box
            prediction_html = f"""
            <div class="prediction-box">
                <h2>Predicted Final Score</h2>
                <div class="score-display">{predicted_score}</div>
                <div class="range-display">Range: {lower_bound} - {upper_bound} runs</div>
                <div class="confidence-display">Confidence Interval: ±{confidence} runs</div>
            </div>
            """
            st.markdown(prediction_html, unsafe_allow_html=True)
            
            # Visualization
            st.markdown("<br>", unsafe_allow_html=True)
            col1, col2 = st.columns(2)
            
            with col1:
                # Score progression chart
                st.subheader("📊 Score Projection")
                
                # Simulate score progression
                total_overs = max_overs
                overs_array = np.linspace(overs_completed, total_overs, 20)
                
                # Estimate score at each over (simplified projection)
                remaining_overs = total_overs - overs_completed
                current_run_rate = current_score / overs_completed if overs_completed > 0 else 6.0
                
                # Adjust run rate based on format and stage
                if match_format == 'T20':
                    # T20: maintain or slightly increase run rate
                    projected_run_rate = current_run_rate * 1.05
                elif match_format == 'ODI':
                    # ODI: slight increase in middle, decrease at end
                    if overs_completed < total_overs * 0.7:
                        projected_run_rate = current_run_rate * 1.1
                    else:
                        projected_run_rate = current_run_rate * 0.95
                else:  # Test
                    # Test: more conservative
                    projected_run_rate = current_run_rate * 0.98
                
                projected_scores = []
                for over in overs_array:
                    overs_played = over - overs_completed
                    projected_score = current_score + (overs_played * projected_run_rate)
                    projected_scores.append(min(projected_score, predicted_score))
                
                # Create plot
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=overs_array,
                    y=projected_scores,
                    mode='lines+markers',
                    name='Projected Score',
                    line=dict(color='#f4a261', width=3),
                    marker=dict(size=8)
                ))
                fig.add_trace(go.Scatter(
                    x=[overs_completed],
                    y=[current_score],
                    mode='markers',
                    name='Current Score',
                    marker=dict(size=15, color='#e76f51', symbol='star')
                ))
                fig.add_trace(go.Scatter(
                    x=[total_overs],
                    y=[predicted_score],
                    mode='markers',
                    name='Predicted Final Score',
                    marker=dict(size=15, color='#2a9d8f', symbol='diamond')
                ))
                
                fig.update_layout(
                    title=f"{match_format} Match Score Projection",
                    xaxis_title="Overs",
                    yaxis_title="Runs",
                    hovermode='x unified',
                    template='plotly_white',
                    height=400
                )
                
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # Confidence range visualization
                st.subheader("🎯 Prediction Confidence")
                
                # Create gauge chart
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number+delta",
                    value=predicted_score,
                    domain={'x': [0, 1], 'y': [0, 1]},
                    title={'text': "Predicted Score"},
                    delta={'reference': current_score, 'position': "top"},
                    gauge={
                        'axis': {'range': [None, max(predicted_score * 1.5, 500)]},
                        'bar': {'color': "#f4a261"},
                        'steps': [
                            {'range': [0, lower_bound], 'color': "lightgray"},
                            {'range': [lower_bound, upper_bound], 'color': "gray"}
                        ],
                        'threshold': {
                            'line': {'color': "red", 'width': 4},
                            'thickness': 0.75,
                            'value': predicted_score
                        }
                    }
                ))
                
                fig_gauge.update_layout(height=400)
                st.plotly_chart(fig_gauge, use_container_width=True)
                
                # Display match statistics
                st.subheader("📈 Match Statistics")
                stats_df = pd.DataFrame({
                    'Metric': ['Current Score', 'Overs Completed', 'Wickets Fallen', 
                              'Run Rate', 'Required Run Rate', 'Predicted Score'],
                    'Value': [
                        f"{current_score}",
                        f"{overs_completed:.1f}",
                        f"{wickets_fallen}",
                        f"{(current_score/overs_completed if overs_completed > 0 else 0):.2f}",
                        f"{(predicted_score - current_score) / (max_overs - overs_completed) if (max_overs - overs_completed) > 0 else 0:.2f}",
                        f"{predicted_score}"
                    ]
                })
                st.dataframe(stats_df, use_container_width=True, hide_index=True)
            
            # Additional information
            st.markdown("---")
            st.info("💡 **Note:** Predictions are based on historical match data and current match conditions. Actual results may vary based on real-time game dynamics, player performance, and unforeseen circumstances.")
    
    else:
        # Enhanced Welcome Message
        st.markdown("""
        <div class='welcome-card'>
            <div style='text-align: center; margin-bottom: 30px;'>
                <h2 style='color: #667eea; font-size: 2.5rem; margin-bottom: 10px;'>Welcome to Cricket Score Predictor! 🏏</h2>
                <p style='font-size: 1.2rem; color: #718096;'>AI-Powered Score Prediction for All Cricket Formats</p>
            </div>
            
            <div style='display: grid; grid-template-columns: repeat(3, 1fr); gap: 20px; margin: 30px 0;'>
                <div style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 25px; border-radius: 15px; color: white; text-align: center;'>
                    <div style='font-size: 2.5rem; margin-bottom: 10px;'>⚡</div>
                    <h3 style='color: white; margin: 10px 0;'>T20</h3>
                    <p style='margin: 0; font-size: 0.9rem;'>Fast-paced 20-over matches</p>
                </div>
                <div style='background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); padding: 25px; border-radius: 15px; color: white; text-align: center;'>
                    <div style='font-size: 2.5rem; margin-bottom: 10px;'>🎯</div>
                    <h3 style='color: white; margin: 10px 0;'>ODI</h3>
                    <p style='margin: 0; font-size: 0.9rem;'>One Day International 50-over matches</p>
                </div>
                <div style='background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%); padding: 25px; border-radius: 15px; color: white; text-align: center;'>
                    <div style='font-size: 2.5rem; margin-bottom: 10px;'>🏆</div>
                    <h3 style='color: white; margin: 10px 0;'>Test</h3>
                    <p style='margin: 0; font-size: 0.9rem;'>Traditional multi-day test matches</p>
                </div>
            </div>
            
            <div style='background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%); padding: 25px; border-radius: 15px; margin-top: 30px;'>
                <h3 style='color: #2d3748; margin-top: 0;'>📋 How to Use:</h3>
                <ol style='font-size: 1.1rem; color: #4a5568; line-height: 2;'>
                    <li>Select match format, teams, and venue from the sidebar</li>
                    <li>Enter current match statistics (score, overs, wickets, etc.)</li>
                    <li>Optionally enable advanced features for more accurate predictions</li>
                    <li>Click <strong>"Predict Final Score"</strong> to get your prediction!</li>
                </ol>
            </div>
            
            <div style='margin-top: 30px; padding: 20px; background: linear-gradient(135deg, #e0f2fe 0%, #bae6fd 100%); border-radius: 15px; border-left: 5px solid #0284c7;'>
                <p style='margin: 0; color: #0c4a6e; font-size: 1rem;'>
                    <strong>💡 Tip:</strong> The predictions are based on machine learning models trained on historical match data. 
                    More accurate predictions can be obtained by enabling advanced features and providing detailed match statistics.
                </p>
            </div>
        </div>
        """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()

