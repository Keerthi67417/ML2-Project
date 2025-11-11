import React, { useRef, useState } from 'react';
import CanvasDraw from 'react-canvas-draw';
import axios from 'axios';
import './App.css';

function App() {
  const canvasRef = useRef(null);
  const [prediction, setPrediction] = useState(null);
  const [confidence, setConfidence] = useState(null);

  const handlePredict = async () => {
    const canvas = canvasRef.current.canvas.drawing;
    canvas.toBlob(async (blob) => {
      const formData = new FormData();
      formData.append('file', blob, 'digit.png');

      try {
        const response = await axios.post('http://localhost:8000/predict/', formData, {
          headers: {
            'Content-Type': 'multipart/form-data',
          },
        });
        setPrediction(response.data.prediction);
        setConfidence(response.data.confidence ?? null);
      } catch (error) {
        console.error('Error predicting:', error);
      }
    });
  };

  const handleClear = () => {
    canvasRef.current.clear();
    setPrediction(null);
    setConfidence(null);
  };

  return (
    <div className="App">
      <h1>Handwritten Digit Recognition</h1>
      <div className="canvas-container">
        <CanvasDraw
          ref={canvasRef}
          brushRadius={14}
          lazyRadius={2}
          canvasWidth={280}
          canvasHeight={280}
        />
      </div>
      <div className="controls">
        <button onClick={handlePredict}>Predict</button>
        <button onClick={handleClear}>Clear</button>
      </div>
      {prediction !== null && (
        <div className="prediction">
          <h2>Prediction: {prediction}</h2>
          {confidence !== null && (
            <div className="confidence">Confidence: {Math.round(confidence * 100)}%</div>
          )}
        </div>
      )}
    </div>
  );
}

export default App;
