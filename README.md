# Weather Prediction ML Application

A simple and modular weather prediction application using three machine learning algorithms: Linear Regression, Decision Tree, and Random Forest.

## 🚀 Features

- **Three ML Models**: Linear Regression, Decision Tree, and Random Forest
- **Web Interface**: Simple and clean UI for making predictions
- **Docker Support**: Containerized application for easy deployment
- **CI/CD Pipeline**: GitHub Actions workflow for automated testing
- **Easy Configuration**: Change datasets with minimal code modifications

## 📁 Project Structure

```
ml_test/
├── config.py                          # Configuration file (MODIFY THIS FOR NEW DATASETS)
├── linear_regression.py               # Linear Regression model
├── decision_tree.py                   # Decision Tree model
├── random_forest.py                   # Random Forest model
├── app.py                             # Flask web application
├── templates/
│   └── index.html                     # Web interface
├── models/                            # Trained models (auto-generated)
├── requirements.txt                   # Python dependencies
├── Dockerfile                         # Docker configuration
├── .github/workflows/main.yml         # CI/CD pipeline
└── 9.weather_prediction_dataset-weather forecasting.csv
```

## 🔧 Quick Setup

### Option 1: Local Setup

1. **Install dependencies**:
```bash
pip install -r requirements.txt
```

2. **Train models** (optional - will auto-train on first run):
```bash
python linear_regression.py
python decision_tree.py
python random_forest.py
```

3. **Run the application**:
```bash
python app.py
```

4. **Open browser**: Navigate to `http://localhost:5000`

### Option 2: Docker Setup

1. **Build Docker image**:
```bash
docker build -t weather-prediction .
```

2. **Run container**:
```bash
docker run -p 5000:5000 weather-prediction
```

3. **Open browser**: Navigate to `http://localhost:5000`

## 🔄 How to Change Dataset

To use a different dataset, only modify the `config.py` file:

```python
# config.py

# 1. Change dataset path
DATASET_PATH = "your_new_dataset.csv"

# 2. Change target column (what you want to predict)
TARGET_COLUMN = "your_target_column"

# 3. Change feature columns (input features)
FEATURE_COLUMNS = [
    "feature1",
    "feature2",
    "feature3",
    # Add more features as needed
]
```

That's it! The application will automatically adapt to your new dataset.

## 🌐 Using the Web Interface

1. Enter values for all input features
2. Click "Get Predictions"
3. View predictions from all three models

## 🧪 Running Tests

The GitHub Actions pipeline automatically:
- Tests all Python files
- Trains all models
- Builds Docker image
- Validates the application

To run locally, push to GitHub and check the Actions tab.

## 📊 Model Information

### Linear Regression
- Simple and fast
- Assumes linear relationships
- Good baseline model

### Decision Tree
- Handles non-linear relationships
- Easy to interpret
- Can overfit without proper tuning

### Random Forest
- Ensemble of decision trees
- Usually best performance
- More robust to overfitting

## 🐳 Docker Commands

**Build image**:
```bash
docker build -t weather-prediction .
```

**Run container**:
```bash
docker run -p 5000:5000 weather-prediction
```

**Run in background**:
```bash
docker run -d -p 5000:5000 weather-prediction
```

**Stop container**:
```bash
docker stop $(docker ps -q --filter ancestor=weather-prediction)
```

## 🔄 CI/CD Pipeline

The GitHub Actions workflow (`.github/workflows/main.yml`) automatically:

1. **On Push/PR**:
   - Sets up Python environment
   - Installs dependencies
   - Trains all models
   - Tests Flask app
   - Builds Docker image

2. **Deployment** (optional):
   - Uncomment the deploy section in `main.yml`
   - Add Docker Hub credentials to GitHub secrets
   - Automatically pushes to Docker Hub on main branch

### Adding GitHub Secrets (for deployment):
1. Go to your GitHub repository
2. Settings → Secrets and variables → Actions
3. Add:
   - `DOCKER_USERNAME`: Your Docker Hub username
   - `DOCKER_PASSWORD`: Your Docker Hub password/token

## 📝 API Endpoints

- `GET /` - Home page with input form
- `POST /predict` - Make predictions (returns JSON)
- `POST /train` - Retrain all models (optional)

### Example API Request:

```bash
curl -X POST http://localhost:5000/predict \
  -F "BASEL_humidity=0.89" \
  -F "BASEL_pressure=1.0286" \
  -F "BASEL_cloud_cover=8" \
  -F "BASEL_precipitation=0.03"
```

## 🛠️ Troubleshooting

**Models not found**: The app will auto-train models on first run. Wait a moment for training to complete.

**Port already in use**: Change the port in `config.py`:
```python
FLASK_PORT = 8000  # or any available port
```

**Docker build fails**: Ensure Docker is running and you have enough disk space.

**GitHub Actions fails**: Check that your CSV file is committed to the repository.

## 📦 Dependencies

- Flask: Web framework
- pandas: Data manipulation
- scikit-learn: Machine learning models
- numpy: Numerical computations
- gunicorn: Production server

## 🎯 Future Improvements

- Add more ML algorithms
- Add model comparison metrics
- Add data visualization
- Add model retraining endpoint
- Add prediction history
- Add unit tests

## 📄 License

This project is open source and available for educational purposes.

## 🤝 Contributing

Feel free to fork, modify, and use this project for your needs!

---

**Made with ❤️ for simple and clean ML deployments**
