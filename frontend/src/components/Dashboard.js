import React, { useState, useRef } from 'react';
import './Dashboard.css';

function Dashboard({ user, onLogout }) {
  const [selectedFile, setSelectedFile] = useState(null);
  const [prediction, setPrediction] = useState(null);
  const [loading, setLoading] = useState(false);
  const [history, setHistory] = useState(user.predictionHistory || []);
  const fileInputRef = useRef(null);

  const handleFileSelect = (event) => {
    const file = event.target.files[0];
    if (file && file.type.startsWith('image/')) {
      setSelectedFile(file);
      setPrediction(null);
    }
  };

  const handlePredict = async () => {
    if (!selectedFile) return;

    setLoading(true);

    try {
      // Create FormData for file upload
      const formData = new FormData();
      formData.append('image', selectedFile);

      // Call backend API
      const response = await fetch('http://localhost:5000/api/predict', {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        throw new Error('Prediction failed');
      }

      const result = await response.json();

      const newPrediction = {
        id: Date.now(),
        timestamp: new Date().toISOString(),
        filename: selectedFile.name,
        result: result,
        imageUrl: URL.createObjectURL(selectedFile)
      };

      // Update history
      const updatedHistory = [newPrediction, ...history];
      setHistory(updatedHistory);
      setPrediction(newPrediction);

      // Save to localStorage
      localStorage.setItem(`neurotwin_history_${user.username}`, JSON.stringify(updatedHistory));

    } catch (error) {
      console.error('Prediction failed:', error);
      alert('Prediction failed. Please make sure the backend is running.');
    } finally {
      setLoading(false);
    }
  };

  // Mock API call (replace with actual backend call)
  const simulatePredictionAPI = async (formData) => {
    // Simulate network delay
    await new Promise(resolve => setTimeout(resolve, 2000));

    // Mock prediction results
    const behaviors = [
      'Hand_Flapping', 'Avoid_Eye_Contact', 'Finger_Flicking',
      'Hand_Clapping', 'Toe_Walking', 'Jumping'
    ];

    const randomBehavior = behaviors[Math.floor(Math.random() * behaviors.length)];
    const confidence = (Math.random() * 0.4 + 0.6).toFixed(2); // 0.6-1.0

    return {
      behavior: randomBehavior,
      confidence: parseFloat(confidence),
      allProbabilities: behaviors.reduce((acc, behavior) => {
        acc[behavior] = behavior === randomBehavior ? parseFloat(confidence) :
                       (Math.random() * 0.3).toFixed(2);
        return acc;
      }, {})
    };
  };

  const getTreatmentRecommendation = (behavior) => {
    const treatments = {
      'Hand_Flapping': {
        urgency: 'LOW',
        actions: ['Provide alternative stimming tools', 'Occupational therapy'],
        duration: '5-10 minutes'
      },
      'Avoid_Eye_Contact': {
        urgency: 'MEDIUM',
        actions: ['Do not force eye contact', 'Social skills training'],
        duration: '15-30 minutes'
      },
      'Finger_Flicking': {
        urgency: 'LOW',
        actions: ['Identify triggers', 'Provide fidget toys'],
        duration: '5-10 minutes'
      }
    };
    return treatments[behavior] || {
      urgency: 'MEDIUM',
      actions: ['Consult specialist', 'Monitor behavior'],
      duration: '15-30 minutes'
    };
  };

  return (
    <div className="dashboard">
      <header className="dashboard-header">
        <div className="header-left">
          <h1>🧠 NeuroTwin Dashboard</h1>
          <p>Welcome, {user.name}!</p>
        </div>
        <div className="header-right">
          <button onClick={onLogout} className="logout-btn">
            Logout
          </button>
        </div>
      </header>

      <div className="dashboard-content">
        <div className="upload-section">
          <h2>Behavior Detection</h2>
          <div className="upload-area">
            <input
              type="file"
              ref={fileInputRef}
              onChange={handleFileSelect}
              accept="image/*"
              style={{ display: 'none' }}
            />
            <button
              onClick={() => fileInputRef.current.click()}
              className="upload-btn"
            >
              📁 Choose Image
            </button>
            {selectedFile && (
              <div className="file-info">
                <p>Selected: {selectedFile.name}</p>
                <img
                  src={URL.createObjectURL(selectedFile)}
                  alt="Preview"
                  className="image-preview"
                />
              </div>
            )}
          </div>

          <button
            onClick={handlePredict}
            disabled={!selectedFile || loading}
            className="predict-btn"
          >
            {loading ? '🔄 Analyzing...' : '🔍 Analyze Behavior'}
          </button>
        </div>

        {prediction && (
          <div className="results-section">
            <h2>Analysis Results</h2>
            <div className="result-card">
              <div className="result-header">
                <h3>Detected: {prediction.result.behavior}</h3>
                <span className="confidence">
                  Confidence: {(prediction.result.confidence * 100).toFixed(1)}%
                </span>
              </div>

              <div className="treatment-info">
                <h4>Treatment Recommendation</h4>
                {(() => {
                  const treatment = getTreatmentRecommendation(prediction.result.behavior);
                  return (
                    <div className="treatment-details">
                      <span className={`urgency ${treatment.urgency.toLowerCase()}`}>
                        {treatment.urgency}
                      </span>
                      <ul>
                        {treatment.actions.map((action, index) => (
                          <li key={index}>{action}</li>
                        ))}
                      </ul>
                      <p><strong>Duration:</strong> {treatment.duration}</p>
                    </div>
                  );
                })()}
              </div>
            </div>
          </div>
        )}

        <div className="history-section">
          <h2>Prediction History</h2>
          {history.length === 0 ? (
            <p className="no-history">No predictions yet. Upload an image to get started!</p>
          ) : (
            <div className="history-list">
              {history.map((item) => (
                <div key={item.id} className="history-item">
                  <img src={item.imageUrl} alt="Prediction" className="history-image" />
                  <div className="history-details">
                    <h4>{item.result.behavior}</h4>
                    <p>Confidence: {(item.result.confidence * 100).toFixed(1)}%</p>
                    <p className="timestamp">
                      {new Date(item.timestamp).toLocaleString()}
                    </p>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

export default Dashboard;