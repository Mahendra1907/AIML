# GitHub Setup Instructions

## 🚀 Push to GitHub

Your project is ready to be pushed to GitHub! Follow these steps:

### Step 1: Create a GitHub Repository

1. Go to [GitHub.com](https://github.com) and sign in
2. Click the **"+"** icon in the top right corner
3. Select **"New repository"**
4. Fill in the repository details:
   - **Repository name**: `cricket-score-predictor` (or your preferred name)
   - **Description**: "AI-powered cricket score prediction web application for T20, ODI, and Test matches"
   - **Visibility**: Choose Public or Private
   - **DO NOT** initialize with README, .gitignore, or license (we already have these)
5. Click **"Create repository"**

### Step 2: Push Your Code to GitHub

After creating the repository, GitHub will show you commands to run. Use these commands:

```bash
cd "/Users/durgaprasad/Desktop/AIML PROJECT"

# Add the remote repository (replace YOUR_USERNAME with your GitHub username)
git remote add origin https://github.com/YOUR_USERNAME/cricket-score-predictor.git

# Rename branch to main (if not already)
git branch -M main

# Push to GitHub
git push -u origin main
```

### Alternative: Using SSH (if you have SSH keys set up)

```bash
git remote add origin git@github.com:YOUR_USERNAME/cricket-score-predictor.git
git branch -M main
git push -u origin main
```

### Step 3: Verify

1. Go to your GitHub repository page
2. You should see all your files there
3. The README.md will be automatically displayed on the repository homepage

## 📝 Important Notes

### Files NOT Included (by design):
- `models/` directory - Model files are large and should not be in git
- `cricket_data.csv` - Large data file, excluded via .gitignore
- `*.pkl` files - Model files, excluded via .gitignore

### If Models Need to Be Shared:

If you want to share the trained models, you have a few options:

1. **Use GitHub LFS (Large File Storage)**:
   ```bash
   git lfs install
   git lfs track "*.pkl"
   git add .gitattributes
   git commit -m "Add LFS tracking for model files"
   git add models/
   git commit -m "Add model files"
   git push
   ```

2. **Upload to cloud storage** (Google Drive, Dropbox, etc.) and share the link in README

3. **Create a release** on GitHub and attach model files as release assets

### Recommended: Add Model Training Instructions

Make sure users know they need to:
1. Run `python3 data_generator.py` to generate training data
2. Run `python3 train_model.py` to train models
3. Models will be created in the `models/` directory

## 🎉 You're All Set!

Once pushed, your repository will be live on GitHub and you can:
- Share it with others
- Collaborate with team members
- Deploy it to cloud platforms (Streamlit Cloud, Heroku, etc.)
- Add it to your portfolio

## 🔗 Next Steps (Optional)

1. **Add a license** (MIT, Apache, etc.)
2. **Set up GitHub Actions** for CI/CD
3. **Deploy to Streamlit Cloud** for free hosting
4. **Add badges** to your README (build status, license, etc.)
5. **Create issues and project boards** for future enhancements

---

**Need Help?** Check out the [GitHub Documentation](https://docs.github.com/en/get-started/quickstart/create-a-repo)

