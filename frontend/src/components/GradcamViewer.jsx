import React, { useState, useRef } from 'react';

export default function GradcamViewer({ originalUrl, heatmapBase64 }) {
  const [viewMode, setViewMode] = useState('side'); // 'side' or 'slider'
  const [sliderPos, setSliderPos] = useState(50);
  const containerRef = useRef(null);

  const gradcamSrc = heatmapBase64.startsWith('data:')
    ? heatmapBase64
    : `data:image/png;base64,${heatmapBase64}`;

  const handleMouseMove = (e) => {
    if (!containerRef.current) return;
    const rect = containerRef.current.getBoundingClientRect();
    let x = e.clientX - rect.left;
    if (x < 0) x = 0;
    if (x > rect.width) x = rect.width;
    setSliderPos((x / rect.width) * 100);
  };

  return (
    <div class="visualizer-container">
      <div class="visualizer-header">
        <span class="visualizer-title">Explainability Map</span>
        <div class="view-mode-toggle">
          <button
            type="button"
            class={`toggle-btn ${viewMode === 'side' ? 'active' : ''}`}
            onClick={() => setViewMode('side')}
          >
            Side-by-Side
          </button>
          <button
            type="button"
            class={`toggle-btn ${viewMode === 'slider' ? 'active' : ''}`}
            onClick={() => setViewMode('slider')}
          >
            Interactive Overlay
          </button>
        </div>
      </div>

      <div class="visualizer-wrapper">
        {viewMode === 'side' ? (
          <div class="side-by-side-view">
            <div class="image-box">
              <div class="image-box-header">
                <span>Original Image</span>
              </div>
              <div class="image-frame">
                <img src={originalUrl} alt="Original Input" />
              </div>
            </div>

            <div class="image-box gradcam-box">
              <div class="image-box-header">
                <span>Grad-CAM Heatmap (Base64)</span>
                <a href={gradcamSrc} download="gradcam-heatmap.png" class="btn-icon" title="Download Heatmap">
                  <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                    <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>
                    <polyline points="7 10 12 15 17 10"/>
                    <line x1="12" y1="15" x2="12" y2="3"/>
                  </svg>
                </a>
              </div>
              <div class="image-frame">
                <img src={gradcamSrc} alt="Grad-CAM Heatmap" />
              </div>
            </div>
          </div>
        ) : (
          <div class="slider-view">
            <div
              class="comparison-slider-container"
              ref={containerRef}
              onMouseMove={handleMouseMove}
              onTouchMove={(e) => handleMouseMove(e.touches[0])}
            >
              <img class="slider-image bottom-image" src={gradcamSrc} alt="Grad-CAM Overlay" />
              <div class="slider-image top-image-wrap" style={{ width: `${sliderPos}%` }}>
                <img class="slider-image top-image" src={originalUrl} alt="Original Input" />
              </div>
              <div class="slider-divider" style={{ left: `${sliderPos}%` }}>
                <div class="slider-button">
                  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
                    <polyline points="15 18 9 12 15 6"></polyline>
                  </svg>
                  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
                    <polyline points="9 18 15 12 9 6"></polyline>
                  </svg>
                </div>
              </div>
            </div>
            <p class="slider-hint">Hover or drag across to compare original image vs. model focus heatmap.</p>
          </div>
        )}
      </div>

      {/* Heatmap Legend */}
      <div class="heatmap-legend">
        <span class="legend-title">Grad-CAM Focus Scale:</span>
        <div class="legend-gradient"></div>
        <div class="legend-labels">
          <span>Low Focus</span>
          <span>Medium</span>
          <span>High Focus</span>
        </div>
      </div>
    </div>
  );
}
