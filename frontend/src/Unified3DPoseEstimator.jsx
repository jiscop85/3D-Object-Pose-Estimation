import React, { useState, useRef } from 'react';
import './Unified3DPoseEstimator.css';

const API_BASE_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000';

function Unified3DPoseEstimator() {
  const [image, setImage] = useState(null);
  const [loading, setLoading] = useState(false);
  const [results, setResults] = useState(null);
  const [estimationType, setEstimationType] = useState('unified');
  const fileInputRef = useRef(null);

  const handleImageSelect = (event) => {
    const file = event.target.files[0];
    if (file) {
      const reader = new FileReader();
      reader.onload = (e) => {
        setImage(e.target.result);
        setResults(null);
      };
      reader.readAsDataURL(file);
    }
  };

  const handleEstimate = async () => {
    if (!image) {
      alert('Please select an image first');
      return;
    }

    setLoading(true);
    try {
      const file = fileInputRef.current.files[0];
      const formData = new FormData();
      formData.append('file', file);

      const endpoint = `/estimate/${estimationType}`;
      const response = await fetch(API_BASE_URL + endpoint, {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        const body = await response.json().catch(() => ({}));
        throw new Error(body.detail || `API error: ${response.status} ${response.statusText}`);
      }

      const data = await response.json();
      setResults(data);
    } catch (error) {
      console.error('Error:', error);
      alert('Error estimating pose: ' + error.message);
    } finally {
      setLoading(false);
    }
  };

  const handleClear = () => {
    setImage(null);
    setResults(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  return (
    <div className="container">
      <div className="control-panel">
        <div className="input-section">
          <input
            ref={fileInputRef}
            type="file"
            accept="image/*"
            onChange={handleImageSelect}
            style={{ display: 'none' }}
          />
          <button
            className="btn btn-primary"
            onClick={() => fileInputRef.current?.click()}
          >
            Select Image
          </button>
          {image && <span className="file-info">Image selected</span>}
        </div>

        <div className="estimation-type-section">
          <label>Estimation Type:</label>
          <div className="radio-group">
            <label>
              <input
                type="radio"
                value="human"
                checked={estimationType === 'human'}
                onChange={(e) => setEstimationType(e.target.value)}
              />
              Human Pose
            </label>
            <label>
              <input
                type="radio"
                value="object"
                checked={estimationType === 'object'}
                onChange={(e) => setEstimationType(e.target.value)}
              />
              Object Pose
            </label>
            <label>
              <input
                type="radio"
                value="unified"
                checked={estimationType === 'unified'}
                onChange={(e) => setEstimationType(e.target.value)}
              />
              Unified (Both)
            </label>
          </div>
        </div>

        <div className="button-group">
          <button
            className="btn btn-success"
            onClick={handleEstimate}
            disabled={!image || loading}
          >
            {loading ? 'Estimating...' : 'Estimate Pose'}
          </button>
          <button
            className="btn btn-danger"
            onClick={handleClear}
            disabled={!image}
          >
            Clear
          </button>
        </div>
      </div>

      <div className="display-section">
        <div className="image-container">
          <h3>Input Image</h3>
          {image ? (
            <img src={image} alt="Input" className="preview-image" />
          ) : (
            <div className="placeholder">No image selected</div>
          )}
        </div>

        {results && (
          <div className="results-container">
            <h3>Estimation Results</h3>
            <div className="results-content">
              {results.success ? (
                <div className="success-results">
                  {results.human_pose && (
                    <div className="result-section">
                      <h4>Human Pose</h4>
                      <div className="detail-box">
                        <p><strong>Detections:</strong> {results.human_pose.num_detections}</p>
                        <p><strong>Keypoints:</strong> {results.human_pose.keypoints?.length || 0}</p>
                        <p><strong>Backend:</strong> {results.human_pose.backend}</p>
                        {results.human_pose.warning && (
                          <p className="error-message">{results.human_pose.warning}</p>
                        )}
                        {results.human_pose.bounding_box && (
                          <details>
                            <summary>Bounding Box</summary>
                            <pre>{JSON.stringify(results.human_pose.bounding_box, null, 2)}</pre>
                          </details>
                        )}
                      </div>
                    </div>
                  )}
                  {results.object_pose && (
                    <div className="result-section">
                      <h4>Object Pose</h4>
                      <div className="detail-box">
                        <p><strong>Detections:</strong> {results.object_pose.num_detections}</p>
                        <p><strong>Corners:</strong> {results.object_pose.corners_3d?.length || 0}</p>
                        {results.object_pose.num_detections === 0 && (
                          <p>No ArUco marker found in the image.</p>
                        )}
                        {results.object_pose.rotation_matrix && (
                          <details>
                            <summary>Rotation Matrix</summary>
                            <pre>{JSON.stringify(results.object_pose.rotation_matrix, null, 2)}</pre>
                          </details>
                        )}
                        {results.object_pose.translation && (
                          <details>
                            <summary>Translation</summary>
                            <pre>{JSON.stringify(results.object_pose.translation, null, 2)}</pre>
                          </details>
                        )}
                      </div>
                    </div>
                  )}
                </div>
              ) : (
                <div className="error-message">
                  <p><strong>Error:</strong> {results.error}</p>
                </div>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

export default Unified3DPoseEstimator;
