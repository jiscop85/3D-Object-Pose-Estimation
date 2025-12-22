import React, { useState, useRef, useCallback, useEffect } from 'react';
import { Camera, Upload, Video, Settings, Play, Pause, RotateCcw, Download, Maximize2, Eye, EyeOff } from 'lucide-react';

const Unified3DPoseEstimator = () => {
  const [activeTab, setActiveTab] = useState('image');
  const [uploadedFile, setUploadedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [isProcessing, setIsProcessing] = useState(false);
  const [results, setResults] = useState(null);
  const [mode, setMode] = useState('unified');
  const [confidence, setConfidence] = useState(0.5);
  const [showOriginal, setShowOriginal] = useState(true);
  const [show3DView, setShow3DView] = useState(true);
  const [isPlaying, setIsPlaying] = useState(false);
  const [fps, setFps] = useState(0);
  
  const fileInputRef = useRef(null);
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const webcamRef = useRef(null);

  // Simulated pose estimation (in production, this calls your Python backend)
  const estimatePose = useCallback(async (imageData) => {
    setIsProcessing(true);
    
    // Simulate API call delay
    await new Promise(resolve => setTimeout(resolve, 1500));
    
    // Mock results based on mode
    const mockResults = {
      humans: mode !== 'objects' ? [
        {
          id: 1,
          bbox: [150, 100, 250, 400],
          keypoints_2d: generateHumanKeypoints2D(200, 250),
          keypoints_3d: generateHumanKeypoints3D(),
          confidence: 0.92
        }
      ] : [],
      objects: mode !== 'humans' ? [
        {
          id: 1,
          label: 'bottle',
          bbox: [400, 200, 480, 380],
          pose_6dof: {
            rotation: [0.1, 0.2, 0.3],
            translation: [0, 0, 1.5]
          },
          confidence: 0.87
        }
      ] : [],
      processing_time: 0.045,
      fps: 22
    };
    
    setResults(mockResults);
    setFps(mockResults.fps);
    setIsProcessing(false);
    
    return mockResults;
  }, [mode]);

  const generateHumanKeypoints2D = (centerX, centerY) => {
    // Generate realistic human pose keypoints (COCO format)
    const keypoints = [];
    const skeleton = [
      [centerX, centerY - 80], // nose
      [centerX - 10, centerY - 90], // left eye
      [centerX + 10, centerY - 90], // right eye
      [centerX - 15, centerY - 85], // left ear
      [centerX + 15, centerY - 85], // right ear
      [centerX - 30, centerY - 40], // left shoulder
      [centerX + 30, centerY - 40], // right shoulder
      [centerX - 35, centerY + 20], // left elbow
      [centerX + 35, centerY + 20], // right elbow
      [centerX - 40, centerY + 80], // left wrist
      [centerX + 40, centerY + 80], // right wrist
      [centerX - 20, centerY + 40], // left hip
      [centerX + 20, centerY + 40], // right hip
      [centerX - 25, centerY + 120], // left knee
      [centerX + 25, centerY + 120], // right knee
      [centerX - 25, centerY + 180], // left ankle
      [centerX + 25, centerY + 180], // right ankle
    ];
    return skeleton;
  };

const generateHumanKeypoints3D = () => {
    // Generate 3D coordinates for visualization
    const keypoints3d = [];
    for (let i = 0; i < 17; i++) {
      keypoints3d.push([
        Math.random() * 2 - 1,
        Math.random() * 2 - 1,
        Math.random() * 1.5
      ]);
    }
    return keypoints3d;
  };

  const handleFileUpload = (e) => {
    const file = e.target.files[0];
    if (file) {
      setUploadedFile(file);
      const url = URL.createObjectURL(file);
      setPreviewUrl(url);
      setResults(null);
    }
  };

  const processImage = async () => {
    if (!uploadedFile) return;
    await estimatePose(previewUrl);
  };

  const drawVisualization = useCallback((canvas, results) => {
    if (!canvas || !results) return;
    
    const ctx = canvas.getContext('2d');
    const img = new Image();
    img.src = previewUrl;
    
    img.onload = () => {
      canvas.width = img.width;
      canvas.height = img.height;
      ctx.drawImage(img, 0, 0);
      
      // Draw human poses
      if (results.humans) {
        results.humans.forEach(human => {
          // Draw skeleton
          ctx.strokeStyle = '#00ff88';
          ctx.lineWidth = 3;
          
          const connections = [
            [0, 1], [0, 2], [1, 3], [2, 4], [0, 5], [0, 6],
            [5, 7], [6, 8], [7, 9], [8, 10], [5, 11], [6, 12],
            [11, 13], [12, 14], [13, 15], [14, 16], [11, 12]
          ];
          
          connections.forEach(([i, j]) => {
            const [x1, y1] = human.keypoints_2d[i];
            const [x2, y2] = human.keypoints_2d[j];
            ctx.beginPath();
            ctx.moveTo(x1, y1);
            ctx.lineTo(x2, y2);
            ctx.stroke();
          });
          
          // Draw keypoints
          human.keypoints_2d.forEach(([x, y]) => {
            ctx.fillStyle = '#00ff88';
            ctx.beginPath();
            ctx.arc(x, y, 5, 0, Math.PI * 2);
            ctx.fill();
            ctx.strokeStyle = '#ffffff';
            ctx.lineWidth = 2;
            ctx.stroke();
          });

  // Draw bbox
          ctx.strokeStyle = '#00ff88';
          ctx.lineWidth = 2;
          ctx.strokeRect(human.bbox[0], human.bbox[1], 
                         human.bbox[2] - human.bbox[0], 
                         human.bbox[3] - human.bbox[1]);
          
          // Label
          ctx.fillStyle = '#00ff88';
          ctx.font = 'bold 14px Arial';
          ctx.fillText(`Person ${human.confidence.toFixed(2)}`, 
                       human.bbox[0], human.bbox[1] - 5);
        });
      }
      
      // Draw object poses
      if (results.objects) {
        results.objects.forEach(obj => {
          const [x1, y1, x2, y2] = obj.bbox;
          const cx = (x1 + x2) / 2;
          const cy = (y1 + y2) / 2;
          
          // Draw bbox
          ctx.strokeStyle = '#ff3366';
          ctx.lineWidth = 2;
          ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
          
          // Draw 6DoF axes
          const axisLength = 50;
          
          // X axis (red)
          ctx.strokeStyle = '#ff0000';
          ctx.lineWidth = 3;
          ctx.beginPath();
          ctx.moveTo(cx, cy);
          ctx.lineTo(cx + axisLength, cy);
          ctx.stroke();
          drawArrowhead(ctx, cx, cy, cx + axisLength, cy, '#ff0000');
          
          // Y axis (green)
          ctx.strokeStyle = '#00ff00';
          ctx.beginPath();
          ctx.moveTo(cx, cy);
          ctx.lineTo(cx, cy - axisLength);
          ctx.stroke();
          drawArrowhead(ctx, cx, cy, cx, cy - axisLength, '#00ff00');
          
          // Z axis (blue) - perspective
          ctx.strokeStyle = '#0088ff';
          ctx.beginPath();
          ctx.moveTo(cx, cy);
          ctx.lineTo(cx + 25, cy + 25);
          ctx.stroke();
          drawArrowhead(ctx, cx, cy, cx + 25, cy + 25, '#0088ff');
          
          // Label
          ctx.fillStyle = '#ff3366';
          ctx.font = 'bold 14px Arial';
          ctx.fillText(`${obj.label} ${obj.confidence.toFixed(2)}`, x1, y1 - 5);
        });
      }
    };
  }, [previewUrl]);

 const drawArrowhead = (ctx, fromX, fromY, toX, toY, color) => {
    const headlen = 10;
    const angle = Math.atan2(toY - fromY, toX - fromX);
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.moveTo(toX, toY);
    ctx.lineTo(toX - headlen * Math.cos(angle - Math.PI / 6),
               toY - headlen * Math.sin(angle - Math.PI / 6));
    ctx.lineTo(toX - headlen * Math.cos(angle + Math.PI / 6),
               toY - headlen * Math.sin(angle + Math.PI / 6));
    ctx.closePath();
    ctx.fill();
  };

  useEffect(() => {
    if (results && canvasRef.current) {
      drawVisualization(canvasRef.current, results);
    }
  }, [results, drawVisualization]);

  const Simple3DView = ({ results }) => {
    if (!results || (!results.humans?.length && !results.objects?.length)) {
      return (
        <div className="flex items-center justify-center h-full text-gray-500">
          <p>No 3D data to display</p>
        </div>
      );
    }

    return (
      <div className="relative w-full h-full bg-gradient-to-br from-gray-900 to-black rounded-lg overflow-hidden">
        <div className="absolute inset-0 flex items-center justify-center">
          <svg width="100%" height="100%" viewBox="-200 -200 400 400">
            {/* Grid */}
            <g opacity="0.2">
              {[-150, -100, -50, 0, 50, 100, 150].map(y => (
                <line key={`h${y}`} x1="-150" y1={y} x2="150" y2={y} stroke="#00ff88" strokeWidth="0.5"/>
              ))}
              {[-150, -100, -50, 0, 50, 100, 150].map(x => (
                <line key={`v${x}`} x1={x} y1="-150" x2={x} y2="150" stroke="#00ff88" strokeWidth="0.5"/>
              ))}
            </g>

            {/* Axes */}
            <g>
              <line x1="0" y1="0" x2="100" y2="0" stroke="#ff0000" strokeWidth="2" markerEnd="url(#arrowRed)"/>
              <text x="110" y="5" fill="#ff0000" fontSize="14">X</text>
              
              <line x1="0" y1="0" x2="0" y2="-100" stroke="#00ff00" strokeWidth="2" markerEnd="url(#arrowGreen)"/>
              <text x="5" y="-110" fill="#00ff00" fontSize="14">Y</text>
              
              <line x1="0" y1="0" x2="50" y2="50" stroke="#0088ff" strokeWidth="2" markerEnd="url(#arrowBlue)"/>
              <text x="55" y="60" fill="#0088ff" fontSize="14">Z</text>
            </g>

            {/* Human skeleton in 3D */}
            {results.humans?.map((human, idx) => (
              <g key={`human-${idx}`} transform="translate(-50, 0)">
                {/* Simplified 3D skeleton */}
                <line x1="0" y1="-80" x2="0" y2="-40" stroke="#00ff88" strokeWidth="3"/>
                <line x1="0" y1="-40" x2="-20" y2="0" stroke="#00ff88" strokeWidth="3"/>
                <line x1="0" y1="-40" x2="20" y2="0" stroke="#00ff88" strokeWidth="3"/>
                <line x1="-20" y1="0" x2="-25" y2="40" stroke="#00ff88" strokeWidth="3"/>
                <line x1="20" y1="0" x2="25" y2="40" stroke="#00ff88" strokeWidth="3"/>
                <line x1="0" y1="-20" x2="-15" y2="10" stroke="#00ff88" strokeWidth="3"/>
                <line x1="0" y1="-20" x2="15" y2="10" stroke="#00ff88" strokeWidth="3"/>
                <line x1="-15" y1="10" x2="-20" y2="50" stroke="#00ff88" strokeWidth="3"/>
                <line x1="15" y1="10" x2="20" y2="50" stroke="#00ff88" strokeWidth="3"/>
                <line x1="-20" y1="40" x2="-20" y2="80" stroke="#00ff88" strokeWidth="3"/>
                <line x1="25" y1="40" x2="25" y2="80" stroke="#00ff88" strokeWidth="3"/>
                <circle cx="0" cy="-80" r="12" fill="#00ff88" opacity="0.8"/>
              </g>
            ))}
