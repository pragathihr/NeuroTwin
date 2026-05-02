import React, { useState } from 'react';
import './Login.css';

function Login({ onLogin }) {
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [error, setError] = useState('');

  const handleSubmit = (e) => {
    e.preventDefault();

    // Simple authentication (in production, this would call an API)
    if (username && password) {
      // Mock user data
      const userData = {
        id: 1,
        username: username,
        name: username.charAt(0).toUpperCase() + username.slice(1),
        role: 'clinician',
        loginTime: new Date().toISOString(),
        predictionHistory: JSON.parse(localStorage.getItem(`neurotwin_history_${username}`) || '[]')
      };

      onLogin(userData);
    } else {
      setError('Please enter both username and password');
    }
  };

  return (
    <div className="login-container">
      <div className="login-card">
        <div className="login-header">
          <h1>🧠 NeuroTwin</h1>
          <h2>Autism Behavior Detection System</h2>
          <p>Login to access the dashboard</p>
        </div>

        <form onSubmit={handleSubmit} className="login-form">
          <div className="form-group">
            <label htmlFor="username">Username</label>
            <input
              type="text"
              id="username"
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              placeholder="Enter your username"
              required
            />
          </div>

          <div className="form-group">
            <label htmlFor="password">Password</label>
            <input
              type="password"
              id="password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder="Enter your password"
              required
            />
          </div>

          {error && <div className="error-message">{error}</div>}

          <button type="submit" className="login-button">
            Login
          </button>
        </form>

        <div className="login-footer">
          <p>Demo credentials: any username/password</p>
        </div>
      </div>
    </div>
  );
}

export default Login;