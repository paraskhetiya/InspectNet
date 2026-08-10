import React, { useRef, useState } from 'react';

export default function Uploader({ file, previewUrl, onFileSelect, onRemove, onAnalyze, loading }) {
  const [isDragOver, setIsDragOver] = useState(false);
  const fileInputRef = useRef(null);

  const handleDragOver = (e) => {
    e.preventDefault();
    setIsDragOver(true);
  };

  const handleDragLeave = (e) => {
    e.preventDefault();
    setIsDragOver(false);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragOver(false);
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      onFileSelect(e.dataTransfer.files[0]);
    }
  };

  const handleFileChange = (e) => {
    if (e.target.files && e.target.files.length > 0) {
      onFileSelect(e.target.files[0]);
    }
  };

  // Generate synthetic sample defect images for 1-click test
  const handleSampleClick = (defectType) => {
    const canvas = document.createElement('canvas');
    canvas.width = 200;
    canvas.height = 200;
    const ctx = canvas.getContext('2d');

    ctx.fillStyle = '#64748b';
    ctx.fillRect(0, 0, 200, 200);

    for (let i = 0; i < 4000; i++) {
      const x = Math.random() * 200;
      const y = Math.random() * 200;
      const val = Math.floor(100 + Math.random() * 80);
      ctx.fillStyle = `rgb(${val},${val},${val})`;
      ctx.fillRect(x, y, 1, 1);
    }

    ctx.lineWidth = 3;
    if (defectType === 'scratches') {
      ctx.strokeStyle = '#1e293b';
      ctx.beginPath();
      ctx.moveTo(30, 40); ctx.lineTo(170, 160);
      ctx.moveTo(40, 30); ctx.lineTo(160, 150);
      ctx.stroke();
    } else if (defectType === 'patches') {
      ctx.fillStyle = '#334155';
      ctx.beginPath();
      ctx.ellipse(100, 100, 45, 30, Math.PI / 4, 0, 2 * Math.PI);
      ctx.fill();
    } else if (defectType === 'crazing') {
      ctx.strokeStyle = '#0f172a';
      ctx.lineWidth = 1.5;
      for (let i = 0; i < 6; i++) {
        ctx.beginPath();
        ctx.moveTo(20 + i * 25, 20); ctx.lineTo(30 + i * 20, 180);
        ctx.stroke();
      }
    } else if (defectType === 'pitted') {
      ctx.fillStyle = '#1e293b';
      for (let i = 0; i < 15; i++) {
        const x = 40 + Math.random() * 120;
        const y = 40 + Math.random() * 120;
        const r = 3 + Math.random() * 6;
        ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI); ctx.fill();
      }
    }

    canvas.toBlob((blob) => {
      const sampleFile = new File([blob], `${defectType}_sample.png`, { type: 'image/png' });
      onFileSelect(sampleFile);
    }, 'image/png');
  };

  return (
    <section class="panel input-panel">
      <div class="panel-header">
        <h2><span class="step-num">1</span> Upload Image</h2>
      </div>

      {/* Drag & Drop Area */}
      <div
        class={`dropzone ${isDragOver ? 'drag-over' : ''}`}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        onClick={() => fileInputRef.current && fileInputRef.current.click()}
      >
        <input
          type="file"
          ref={fileInputRef}
          accept="image/jpeg,image/png,image/bmp"
          class="file-input"
          onChange={handleFileChange}
        />

        {!previewUrl ? (
          <div class="dropzone-content">
            <div class="upload-icon">
              <svg width="40" height="40" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
                <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>
                <polyline points="17 8 12 3 7 8"/>
                <line x1="12" y1="3" x2="12" y2="15"/>
              </svg>
            </div>
            <p class="dropzone-title">Drag & drop defect image here</p>
            <p class="dropzone-sub">or click to browse from computer (JPEG, PNG, BMP &lt; 10MB)</p>
          </div>
        ) : (
          <div class="preview-overlay">
            <img src={previewUrl} alt="Selected Surface" />
            <button
              type="button"
              class="btn-remove"
              onClick={(e) => {
                e.stopPropagation();
                onRemove();
              }}
              title="Remove image"
            >
              &times;
            </button>
            <div class="file-info">{file ? file.name : 'Selected Image'}</div>
          </div>
        )}
      </div>

      {/* Sample Quick Chips */}
      <div class="samples-section">
        <p class="samples-title">Or test with a sample defect preset:</p>
        <div class="samples-grid">
          <button type="button" class="sample-chip" onClick={() => handleSampleClick('scratches')}>
            <span class="dot defect-scratch"></span> Scratches
          </button>
          <button type="button" class="sample-chip" onClick={() => handleSampleClick('patches')}>
            <span class="dot defect-patch"></span> Patches
          </button>
          <button type="button" class="sample-chip" onClick={() => handleSampleClick('crazing')}>
            <span class="dot defect-crazing"></span> Crazing
          </button>
          <button type="button" class="sample-chip" onClick={() => handleSampleClick('pitted')}>
            <span class="dot defect-pitted"></span> Pitted Surface
          </button>
        </div>
      </div>

      {/* Action Button */}
      <button
        class="btn-primary"
        disabled={!file || loading}
        onClick={onAnalyze}
      >
        <span class="btn-text">
          {loading ? 'Processing Model Inference...' : 'Run Inspection & Grad-CAM'}
        </span>
        {loading && <span class="spinner"></span>}
      </button>
    </section>
  );
}
