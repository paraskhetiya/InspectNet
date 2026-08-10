import React, { useState, useEffect, useCallback } from 'react';
import Header from './components/Header';
import Uploader from './components/Uploader';
import MetricsDashboard from './components/MetricsDashboard';
import GradcamViewer from './components/GradcamViewer';
import './App.css';

// Determine API endpoints (using Vite proxy in dev, direct Railway in prod)
const isDev = import.meta.env.DEV;
const HEALTH_URL = isDev ? '/api/health' : 'https://inspectnet.up.railway.app/health';
const PREDICT_URL = isDev ? '/api/predict/explain' : 'https://inspectnet.up.railway.app/predict/explain';

export default function App() {
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [status, setStatus] = useState({ online: false, checking: true, text: 'Connecting to Backend...' });

  const checkHealth = useCallback(async () => {
    setStatus({ online: false, checking: true, text: 'Ping Backend...' });
    const t0 = performance.now();
    try {
      // Clean simple GET fetch without triggering preflight CORS block
      const res = await fetch(HEALTH_URL);
      const elapsed = Math.round(performance.now() - t0);
      if (res.ok) {
        const data = await res.json();
        if (data.model_loaded !== false) {
          setStatus({ online: true, checking: false, text: `Backend Online (${elapsed}ms)` });
        } else {
          setStatus({ online: false, checking: false, text: 'Model Load Failure' });
        }
      } else {
        setStatus({ online: false, checking: false, text: `HTTP ${res.status}` });
      }
    } catch (err) {
      console.warn('Health check fetch error:', err);
      // Fallback try direct Railway URL if proxy attempt fails
      try {
        const directRes = await fetch('https://inspectnet.up.railway.app/health');
        if (directRes.ok) {
          setStatus({ online: true, checking: false, text: 'Backend Online (Direct)' });
          return;
        }
      } catch (e) {}
      setStatus({ online: false, checking: false, text: 'Backend Offline / Connecting...' });
    }
  }, []);

  useEffect(() => {
    checkHealth();
    const interval = setInterval(checkHealth, 20000);
    return () => clearInterval(interval);
  }, [checkHealth]);

  const handleFileSelect = (selectedFile) => {
    setFile(selectedFile);
    setResult(null);
    setError(null);
    const url = URL.createObjectURL(selectedFile);
    setPreviewUrl(url);
  };

  const handleRemoveFile = () => {
    setFile(null);
    setPreviewUrl(null);
    setResult(null);
    setError(null);
  };

  const handleAnalyze = async () => {
    if (!file) return;

    setLoading(true);
    setError(null);
    setResult(null);

    const formData = new FormData();
    formData.append('file', file);

    try {
      let res = await fetch(PREDICT_URL, {
        method: 'POST',
        body: formData,
      });

      if (!res.ok && isDev) {
        // Fallback to direct URL if proxy fails
        res = await fetch('https://inspectnet.up.railway.app/predict/explain', {
          method: 'POST',
          body: formData,
        });
      }

      if (!res.ok) {
        const errTxt = await res.text();
        throw new Error(`Server status ${res.status}: ${errTxt}`);
      }

      const data = await res.json();
      setResult(data);
      setStatus({ online: true, checking: false, text: 'Backend Online' });
    } catch (err) {
      console.error('Inference error:', err);
      setError(err.message || 'Unable to connect to Railway backend');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="app-root">
      <div className="bg-glow blob-1"></div>
      <div className="bg-glow blob-2"></div>

      <div className="app-container">
        <Header status={status} />

        <main className="main-content">
          <Uploader
            file={file}
            previewUrl={previewUrl}
            onFileSelect={handleFileSelect}
            onRemove={handleRemoveFile}
            onAnalyze={handleAnalyze}
            loading={loading}
          />

          <section className="panel output-panel">
            <div className="panel-header">
              <h2><span className="step-num">2</span> Analysis & Results</h2>
            </div>

            {!result && !loading && !error && (
              <div className="empty-state">
                <div className="empty-icon">
                  <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
                    <rect x="3" y="3" width="18" height="18" rx="2" ry="2"/>
                    <circle cx="8.5" cy="8.5" r="1.5"/>
                    <polyline points="21 15 16 10 5 21"/>
                  </svg>
                </div>
                <h3>Awaiting Surface Image</h3>
                <p>Upload a surface image or select a sample preset on the left to execute model classification and Grad-CAM explainability.</p>
              </div>
            )}

            {loading && (
              <div className="loading-state">
                <div className="pulse-ring"></div>
                <p className="loading-title">Processing Neural Network Inference...</p>
                <p className="loading-sub">Computing convolutional feature activations & generating Grad-CAM heatmap</p>
              </div>
            )}

            {error && (
              <div className="error-state">
                <div className="error-icon">!</div>
                <h3>Analysis Failed</h3>
                <p>{error}</p>
                <button type="button" className="btn-ghost" onClick={handleAnalyze}>Try Again</button>
              </div>
            )}

            {result && !loading && (
              <div className="results-container">
                <MetricsDashboard result={result} />
                <GradcamViewer originalUrl={previewUrl} heatmapBase64={result.heatmap_base64} />
              </div>
            )}
          </section>
        </main>

        <footer className="app-footer">
          <p>InspectNet AI Model Inference &bull; Backend Powered by <a href="https://inspectnet.up.railway.app/docs" target="_blank" rel="noreferrer">Railway API Service</a></p>
        </footer>
      </div>
    </div>
  );
}
