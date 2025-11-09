# Quick Start Guide

## 🚀 Getting Started in 3 Steps

### Step 0: Navigate to Project Directory
**Important:** First, navigate to the project directory:
```bash
cd "/Users/durgaprasad/Desktop/AIML PROJECT"
```

Or if you're in a different location, navigate to wherever you saved the project:
```bash
cd "path/to/AIML PROJECT"
```

### Step 1: Install Dependencies
```bash
pip3 install streamlit pandas numpy scikit-learn joblib plotly
```

**Note for macOS users:** Use `pip3` instead of `pip` if you get a "command not found" error.

### Step 2: Generate Data and Train Models
```bash
# Generate training data
python3 data_generator.py

# Train models
python3 train_model.py
```

**Note:** Make sure you're in the project directory when running these commands.

### Step 3: Run the Web Application
```bash
# Make sure you're in the project directory first!
python3 -m streamlit run streamlit_app.py
```

Or if `streamlit` is in your PATH:
```bash
streamlit run streamlit_app.py
```

The application will open in your browser at `http://localhost:8501`

## 🎯 Using the Application

1. **Select Match Format**: Choose T20, ODI, or Test
2. **Choose Teams**: Select batting and bowling teams
3. **Enter Match Statistics**:
   - Current score
   - Overs completed
   - Wickets fallen
   - Runs in last 5 overs
   - Wickets in last 5 overs
4. **Click "Predict Final Score"** to get the prediction!

## 📊 Expected Results

After training, you should see models with the following performance:
- **T20**: R² = 0.8279 (82.79% accuracy)
- **ODI**: R² = 0.8171 (81.71% accuracy)
- **Test**: R² = 0.8714 (87.14% accuracy)

## ⚠️ Troubleshooting

### File does not exist: streamlit_app.py
If you see `Error: Invalid value: File does not exist: streamlit_app.py`, you're not in the correct directory. Navigate to the project directory first:
```bash
cd "/Users/durgaprasad/Desktop/AIML PROJECT"
python3 -m streamlit run streamlit_app.py
```

You can check your current directory with:
```bash
pwd
```

And list files in the current directory with:
```bash
ls
```

### pip command not found
If you see `zsh: command not found: pip`, use `pip3` instead:
```bash
pip3 install streamlit pandas numpy scikit-learn joblib plotly
```

Alternatively, you can use:
```bash
python3 -m pip install streamlit pandas numpy scikit-learn joblib plotly
```

### XGBoost Issues
If you see errors related to XGBoost, don't worry! The application works perfectly with Random Forest models, which are trained by default.

### Model Not Found
Make sure you've run `train_model.py` before starting the Streamlit app.

### Port Already in Use
If port 8501 is busy, Streamlit will automatically use the next available port.

### streamlit command not found
If `streamlit` command is not found after installation, use:
```bash
python3 -m streamlit run streamlit_app.py
```

## 🎨 Features

- ✅ Multi-format support (T20, ODI, Test)
- ✅ Real-time predictions
- ✅ Visual score projections
- ✅ Confidence intervals
- ✅ Advanced features (optional)
- ✅ Beautiful cricket-themed UI

Enjoy predicting cricket scores! 🏏

