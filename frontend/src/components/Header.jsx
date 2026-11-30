import React from 'react';

export default function Header({ status }) {
  const getStatusDotClass = () => {
    if (status.online) return 'status-dot online';
    if (status.checking) return 'status-dot ping-active';
    return 'status-dot offline';
  };

  return (
    <header className="app-header">
      <div className="brand">
        <div className="logo-icon">
          <img src="/logo.png" alt="InspectNet Logo" className="brand-logo-img" />
        </div>
        <div>
          <h1 className="brand-title">
            <span className="brand-highlight">InspectNet</span>
            <span className="badge-ai">AI VISION</span>
          </h1>
          <p className="subtitle">Surface Defect Classification & Grad-CAM Explainability</p>
        </div>
      </div>

      <div className="backend-status-card">
        <div className="status-indicator">
          <span className={getStatusDotClass()}></span>
          <span className="status-text">{status.text}</span>
        </div>
        <span className="status-url">inspectnet-backend.onrender.com</span>
      </div>
    </header>
  );
}
