# NeuroTwin Web App

A React.js web application for autism behavior detection with user authentication and persistent data.

## Features

- 🔐 User login system
- 📊 Interactive dashboard for behavior detection
- 📈 Prediction history tracking
- 💾 Persistent user data storage
- 🎨 Modern, responsive UI

## Tech Stack

- **Frontend**: React.js 18, React Router
- **Backend**: Flask (Python)
- **Styling**: CSS3
- **State Management**: React Hooks + localStorage

## Project Structure

```
NeuroTwin/
├── frontend/          # React.js application
│   ├── src/
│   │   ├── components/
│   │   │   ├── Login.js/css
│   │   │   └── Dashboard.js/css
│   │   ├── App.js
│   │   └── index.js
│   └── public/
├── backend/           # Flask API
│   ├── app.py
│   └── requirements.txt
└── README.md
```

## Setup Instructions

### 1. Backend Setup

```bash
# Navigate to backend directory
cd backend

# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Run the Flask server
python app.py
```

The backend will run on `http://localhost:5000`

### 2. Frontend Setup

```bash
# Navigate to frontend directory
cd frontend

# Install dependencies
npm install

# Start the development server
npm start
```

The frontend will run on `http://localhost:3000`

## Usage

1. **Login**: Use any username/password combination
2. **Upload Image**: Select an image of autism behavior
3. **Analyze**: Click "Analyze Behavior" to get predictions
4. **View Results**: See detected behavior and treatment recommendations
5. **History**: All predictions are saved and displayed in history

## API Endpoints

### Backend API

- `GET /api/health` - Health check
- `POST /api/predict` - Upload image and get prediction
- `GET /api/treatment/<behavior>` - Get treatment recommendations

### Example API Response

```json
{
  "behavior": "Hand_Flapping",
  "confidence": 0.9234,
  "allProbabilities": {
    "Hand_Flapping": 0.9234,
    "Avoid_Eye_Contact": 0.0345,
    "Finger_Flicking": 0.0211
  }
}
```

## User Data Storage

- User sessions stored in localStorage
- Prediction history saved per user
- Data persists across browser sessions

## Development

### Adding New Behaviors

1. Update the model training data
2. Retrain the TensorFlow model
3. Update treatment recommendations in `backend/app.py`
4. Update frontend treatment logic in `Dashboard.js`

### Styling

- CSS modules for component-specific styles
- Responsive design for mobile/tablet
- Modern gradient backgrounds and shadows

## Deployment

### Production Build

```bash
# Frontend
cd frontend
npm run build

# Backend (deploy Flask app)
# Use Gunicorn for production
pip install gunicorn
gunicorn -w 4 app:app
```

### Docker Deployment

Create `Dockerfile` and `docker-compose.yml` for containerized deployment.

## Troubleshooting

### Backend Issues
- Ensure TensorFlow model files exist
- Check Flask CORS settings
- Verify port 5000 is available

### Frontend Issues
- Clear browser cache
- Check console for JavaScript errors
- Ensure backend is running on port 5000

### Common Errors
- "Failed to fetch": Backend not running
- "Model not loaded": Check model file paths
- "CORS error": Update Flask CORS configuration

## License

This project is for educational and research purposes in autism behavior detection.