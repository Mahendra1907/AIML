# 🏏 Cricket Score Predictor

An AI-powered web application that predicts the first innings final score in cricket matches (T20, ODI, Test) based on live match conditions, player performance, and game context.

## 🎯 Features

- **Multi-Format Support**: Predict scores for T20, ODI, and Test matches
- **Real-Time Prediction**: Get instant predictions based on current match statistics
- **Advanced Features**: Optional parameters like strike rate, bowler economy, weather conditions, pitch type, and ground size
- **Visual Analytics**: Interactive charts showing score projections and confidence intervals
- **ML Models**: Uses XGBoost, LightGBM, and Random Forest algorithms
- **Cricket-Themed UI**: Beautiful, intuitive interface with cricket-inspired design

## 🚀 Installation

1. **Clone the repository** (or navigate to the project directory)

2. **Install dependencies**:
```bash
pip3 install -r requirements.txt
```

**Note for macOS users:** If you get a "command not found: pip" error, use `pip3` instead of `pip`. Alternatively, use `python3 -m pip install -r requirements.txt`.

**Note:** If you encounter issues with XGBoost or LightGBM (they require additional system dependencies), the application will work fine with Random Forest models. To enable XGBoost on macOS:
```bash
brew install libomp
pip3 install xgboost
```

For other platforms, please refer to the XGBoost installation documentation.

## 📊 Data Generation and Model Training

**Note:** The `models/` directory is not included in the repository (excluded via .gitignore) because model files are large. You need to train the models after cloning the repository.

### Step 1: Generate Training Data

Generate synthetic cricket match data for training:

```bash
python3 data_generator.py
```

This will create `cricket_data.csv` with historical match data for all three formats.

### Step 2: Train ML Models

Train the machine learning models:

```bash
python3 train_model.py
```

This will:
- Train separate models for T20, ODI, and Test formats
- Use Random Forest algorithm (XGBoost/LightGBM optional, requires additional setup)
- Save trained models in the `models/` directory
- Display model performance metrics (R², MAE, RMSE)

**Expected Performance:**
- **T20**: R² = 0.8279, MAE = 10.24, RMSE = 12.40
- **ODI**: R² = 0.8171, MAE = 17.51, RMSE = 21.44
- **Test**: R² = 0.8714, MAE = 22.94, RMSE = 27.89

## 🌐 Running the Web Application

**Important:** Make sure you're in the project directory first:
```bash
cd "/Users/durgaprasad/Desktop/AIML PROJECT"
```

Start the Streamlit web application:

```bash
python3 -m streamlit run streamlit_app.py
```

**Note:** If `streamlit` command is not found, use the `python3 -m streamlit` form shown above.

The application will open in your default web browser at `http://localhost:8501`

## 📖 Usage

1. **Select Match Format**: Choose T20, ODI, or Test from the dropdown
2. **Choose Teams**: Select batting and bowling teams
3. **Select Venue**: Choose the match venue
4. **Enter Match Statistics**:
   - Current score
   - Overs completed
   - Wickets fallen
   - Runs in last 5 overs
   - Wickets in last 5 overs
5. **Advanced Features** (Optional):
   - Enable advanced features for more accurate predictions
   - Adjust strike rate, bowler economy
   - Set weather conditions, pitch type, ground size
6. **Predict**: Click "Predict Final Score" to get the prediction

## 📁 Project Structure

```
AIML PROJECT/
│
├── data_generator.py      # Script to generate synthetic cricket data
├── train_model.py         # ML model training script
├── streamlit_app.py       # Main web application
├── requirements.txt       # Python dependencies
├── README.md             # This file
│
├── cricket_data.csv      # Generated training data (created after running data_generator.py)
│
└── models/               # Trained models directory (created after training)
    ├── t20_random_forest_model.pkl
    ├── odi_random_forest_model.pkl
    ├── test_random_forest_model.pkl
    ├── encoding_info.pkl
    └── ... (other model files if XGBoost/LightGBM are enabled)
```

## 🧠 Machine Learning Models

The application supports multiple ML algorithms:

1. **Random Forest Regressor**: Ensemble learning method (default - works out of the box)
2. **XGBoost Regressor**: Gradient boosting framework (requires additional setup)
3. **LightGBM Regressor**: Lightweight gradient boosting (optional)

**Current Setup:** The application uses Random Forest by default, which provides excellent performance without requiring additional system dependencies. The trained models achieve:
- **T20**: R² = 0.8279, MAE = 10.24, RMSE = 12.40
- **ODI**: R² = 0.8171, MAE = 17.51, RMSE = 21.44
- **Test**: R² = 0.8714, MAE = 22.94, RMSE = 27.89

Separate models are trained for each format (T20, ODI, Test) to account for format-specific scoring patterns.

## 📈 Model Evaluation Metrics

- **R² Score**: Coefficient of determination (higher is better)
- **MAE**: Mean Absolute Error (lower is better)
- **RMSE**: Root Mean Squared Error (lower is better)

## 🎨 Features

### Input Parameters

- **Required**:
  - Match format (T20/ODI/Test)
  - Batting team
  - Bowling team
  - Venue
  - Current score
  - Overs completed
  - Wickets fallen
  - Runs in last 5 overs
  - Wickets in last 5 overs

- **Optional (Advanced)**:
  - Strike rate
  - Bowler economy
  - Weather conditions
  - Pitch type
  - Ground size

### Output

- Predicted final first innings score
- Score range with confidence interval
- Visual score projection chart
- Match statistics dashboard

## 🔮 Prediction Features

- **Score Range**: Provides upper and lower bounds for predicted score
- **Confidence Interval**: Shows prediction uncertainty
- **Score Projection**: Visual chart showing projected score progression
- **Match Statistics**: Displays key match metrics and run rates

## 🛠️ Technologies Used

- **Python**: Programming language
- **Streamlit**: Web framework for the UI
- **Scikit-learn**: Machine learning library
- **XGBoost**: Gradient boosting library
- **LightGBM**: Lightweight gradient boosting
- **Pandas**: Data manipulation
- **NumPy**: Numerical computations
- **Plotly**: Interactive visualizations
- **Joblib**: Model persistence

## 📝 Notes

- The application uses synthetic data for training. For production use, consider using real historical cricket match data
- Predictions are based on historical patterns and may not account for all real-time game dynamics
- Model performance may vary based on the quality and quantity of training data

## 🚧 Future Enhancements

- Integration with live cricket APIs (CricAPI, RapidAPI)
- Batch prediction support for multiple matches
- Comparison between different formats
- Player-specific performance analysis
- Real-time match data integration
- More advanced visualization dashboard

## 📄 License

This project is open source and available for educational purposes.

## 🤝 Contributing

Contributions are welcome! Feel free to submit issues, fork the repository, and create pull requests.

## 👤 Author

Created as part of an AI/ML project for cricket score prediction.

---

**Enjoy predicting cricket scores! 🏏**

