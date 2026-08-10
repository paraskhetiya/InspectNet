import React from 'react';

export default function MetricsDashboard({ result }) {
  if (!result) return null;

  const { defect_type, confidence, inference_time_ms } = result;
  const confPct = (confidence * 100).toFixed(1);

  return (
    <div class="metrics-grid">
      {/* Defect Badge */}
      <div class="metric-card">
        <span class="metric-label">Predicted Defect</span>
        <div class="metric-value-wrap">
          <span class="defect-badge">{defect_type ? defect_type.replace('_', ' ') : 'Unknown'}</span>
        </div>
      </div>

      {/* Confidence Score Bar */}
      <div class="metric-card">
        <span class="metric-label">Confidence Score</span>
        <div class="confidence-wrap">
          <div class="confidence-bar-bg">
            <div class="confidence-bar-fill" style={{ width: `${confPct}%` }}></div>
          </div>
          <span class="metric-mono">{confPct}%</span>
        </div>
      </div>

      {/* Latency */}
      <div class="metric-card">
        <span class="metric-label">Inference Latency</span>
        <div class="metric-value-wrap">
          <span class="metric-mono highlight-cyan">{inference_time_ms} ms</span>
        </div>
      </div>
    </div>
  );
}
