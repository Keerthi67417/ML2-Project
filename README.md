# Handwritten Digit Recognizer (FastAPI + React)

A simple web app to draw digits and get predictions using a KNN model trained on MNIST.

## Project Structure
- `backend/` — FastAPI app, model training
- `frontend/` — React app with drawing canvas
- `knn_model.joblib` — trained model (loaded by the backend)

## Prerequisites
- Python 3.10+ (with `pip`)
- Node.js 18+
- npm
- Git (to clone and push)

## Backend: Run API
```bash
# From project root
cd backend
# activate venv (Windows PowerShell)
./venv/Scripts/Activate.ps1
# or cmd
venv\Scripts\activate.bat

# install deps
pip install -r requirements.txt

# optional: retrain model
python train.py

# run the API (from project root or backend)
cd ..
python -m uvicorn backend.main:app --reload --port 8000
```
- API root: `http://127.0.0.1:8000/`
- Health: `http://127.0.0.1:8000/health`
- Docs: `http://127.0.0.1:8000/docs`

## Frontend: Run React App
```bash
cd frontend
npm install
npm start
```
- App opens at `http://localhost:3000/`

## Usage
- Draw a digit centered with solid strokes.
- Click Predict; the app calls `POST /predict/` and shows prediction + confidence.

## Deploy / Push to GitHub
```bash
# From project root
git init
git add .
git commit -m "Initial commit: FastAPI + React digit recognizer"
# rename default branch
git branch -M main
# set remote (replace with your repo URL)
git remote add origin https://github.com/<your-username>/<your-repo>.git
# push
git push -u origin main
```

If you see authentication prompts, use your GitHub username and a Personal Access Token.

## Notes
- Accuracy improves with centered, thicker strokes.
- Backend preprocessing centers and pads the digit to MNIST-like input.
- To upgrade the model for robustness, consider a small CNN.