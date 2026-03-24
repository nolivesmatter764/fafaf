/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useEffect, useRef, useState, useCallback } from 'react';
import * as tf from '@tensorflow/tfjs';
import * as cocoSsd from '@tensorflow-models/coco-ssd';
import { Camera, Loader2, Maximize2, RefreshCcw, ShieldAlert, Zap, Target, Activity, History, Cpu, Download } from 'lucide-react';
import { motion, AnimatePresence } from 'motion/react';
import { cn } from '@/src/lib/utils';

interface Detection {
  bbox: [number, number, number, number];
  class: string;
  score: number;
}

export default function App() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [model, setModel] = useState<cocoSsd.ObjectDetection | null>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [isCameraActive, setIsCameraActive] = useState(false);
  const [stats, setStats] = useState({ fps: 0, objects: 0, latency: 0 });
  const [facingMode, setFacingMode] = useState<'user' | 'environment'>('environment');
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const [lastDetections, setLastDetections] = useState<Record<string, number[]>>({});
  const [isScanning, setIsScanning] = useState(true);

  // Load the model
  useEffect(() => {
    async function loadModel() {
      try {
        setIsLoading(true);
        await tf.ready();
        const loadedModel = await cocoSsd.load({
          base: 'lite_mobilenet_v2'
        });
        setModel(loadedModel);
        setIsLoading(false);
      } catch (err) {
        console.error('Failed to load model:', err);
        setError('Neural engine initialization failed. Check your connection.');
        setIsLoading(false);
      }
    }
    loadModel();
  }, []);

  // Start camera
  const startCamera = useCallback(async () => {
    try {
      setError(null);
      console.log('Attempting to start camera...');
      
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        throw new Error('Camera API unavailable.');
      }

      const stream = await navigator.mediaDevices.getUserMedia({
        video: { 
          facingMode: { ideal: facingMode },
          width: { ideal: 1920 },
          height: { ideal: 1080 }
        },
        audio: false,
      });
      
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
        setIsCameraActive(true);
      }
    } catch (err: any) {
      console.error('Camera error:', err);
      setError(`Hardware link failed: ${err.name}`);
    }
  }, [facingMode]);

  const stopCamera = useCallback(() => {
    if (videoRef.current && videoRef.current.srcObject) {
      const stream = videoRef.current.srcObject as MediaStream;
      stream.getTracks().forEach(track => track.stop());
      videoRef.current.srcObject = null;
      setIsCameraActive(false);
    }
  }, []);

  // Auto-start
  useEffect(() => {
    startCamera();
    return () => stopCamera();
  }, [startCamera, stopCamera]);

  // Detection loop
  useEffect(() => {
    let animationFrameId: number;
    let lastTime = performance.now();
    let frames = 0;

    const detect = async () => {
      if (!model || !videoRef.current || !canvasRef.current || !isCameraActive || !isScanning) return;

      const video = videoRef.current;
      const canvas = canvasRef.current;
      const ctx = canvas.getContext('2d');

      if (video.readyState === 4 && ctx) {
        if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
          canvas.width = video.videoWidth;
          canvas.height = video.videoHeight;
        }

        const startTime = performance.now();
        const predictions = await model.detect(video);
        const latency = performance.now() - startTime;
        
        ctx.clearRect(0, 0, canvas.width, canvas.height);

        const newSmoothedBoxes: Record<string, number[]> = {};

        predictions.forEach(prediction => {
          // Smooth the box
          const key = prediction.class;
          const smoothed = smoothBox(lastDetections[key], prediction.bbox);
          newSmoothedBoxes[key] = smoothed;

          const [x, y, width, height] = smoothed;
          
          // Draw high-tech box
          ctx.strokeStyle = '#22c55e';
          ctx.lineWidth = 2;
          ctx.setLineDash([10, 5]);
          ctx.strokeRect(x, y, width, height);
          ctx.setLineDash([]);

          // Corner brackets
          const bracketSize = 20;
          ctx.lineWidth = 4;
          // Top Left
          ctx.beginPath(); ctx.moveTo(x, y + bracketSize); ctx.lineTo(x, y); ctx.lineTo(x + bracketSize, y); ctx.stroke();
          // Top Right
          ctx.beginPath(); ctx.moveTo(x + width - bracketSize, y); ctx.lineTo(x + width, y); ctx.lineTo(x + width, y + bracketSize); ctx.stroke();
          // Bottom Left
          ctx.beginPath(); ctx.moveTo(x, y + height - bracketSize); ctx.lineTo(x, y + height); ctx.lineTo(x + bracketSize, y + height); ctx.stroke();
          // Bottom Right
          ctx.beginPath(); ctx.moveTo(x + width - bracketSize, y + height); ctx.lineTo(x + width, y + height); ctx.lineTo(x + width, y + height - bracketSize); ctx.stroke();

          // Label
          ctx.fillStyle = 'rgba(34, 197, 94, 0.8)';
          const text = `${prediction.class.toUpperCase()} // ${Math.round(prediction.score * 100)}%`;
          ctx.font = 'bold 14px JetBrains Mono';
          const textWidth = ctx.measureText(text).width;
          ctx.fillRect(x, y - 30, textWidth + 20, 30);

          ctx.fillStyle = '#000';
          ctx.fillText(text, x + 10, y - 10);

          // Add to history if new or high confidence
          if (prediction.score > 0.8) {
            setHistory(prev => {
              const exists = prev.find(h => h.class === prediction.class && (new Date().getTime() - h.timestamp.getTime() < 5000));
              if (exists) return prev;
              return [{
                id: Math.random().toString(36).substr(2, 9),
                class: prediction.class,
                timestamp: new Date(),
                score: prediction.score
              }, ...prev].slice(0, 10);
            });
          }
        });

        setLastDetections(newSmoothedBoxes);

        frames++;
        const now = performance.now();
        if (now - lastTime >= 1000) {
          setStats({
            fps: Math.round((frames * 1000) / (now - lastTime)),
            objects: predictions.length,
            latency: Math.round(latency)
          });
          frames = 0;
          lastTime = now;
        }
      }

      animationFrameId = requestAnimationFrame(detect);
    };

    if (isCameraActive && model) detect();
    return () => cancelAnimationFrame(animationFrameId);
  }, [isCameraActive, model, lastDetections, isScanning]);

  const takeSnapshot = () => {
    if (!videoRef.current || !canvasRef.current) return;
    const tempCanvas = document.createElement('canvas');
    tempCanvas.width = videoRef.current.videoWidth;
    tempCanvas.height = videoRef.current.videoHeight;
    const ctx = tempCanvas.getContext('2d');
    if (ctx) {
      ctx.drawImage(videoRef.current, 0, 0);
      ctx.drawImage(canvasRef.current, 0, 0);
      const link = document.createElement('a');
      link.download = `vision-scan-${new Date().getTime()}.png`;
      link.href = tempCanvas.toDataURL();
      link.click();
    }
  };

  const switchCamera = () => {
    setFacingMode(prev => prev === 'user' ? 'environment' : 'user');
    stopCamera();
    setTimeout(startCamera, 300);
  };

  return (
    <div className="min-h-screen bg-zinc-950 text-zinc-100 flex flex-col p-4 md:p-8 overflow-hidden">
      {/* Top Bar */}
      <header className="flex items-center justify-between mb-8">
        <div className="flex items-center gap-4">
          <div className="w-12 h-12 rounded-2xl bg-green-500 flex items-center justify-center shadow-[0_0_20px_rgba(34,197,94,0.4)]">
            <Target className="text-black w-7 h-7" />
          </div>
          <div>
            <h1 className="text-2xl font-black tracking-tighter uppercase italic glow-text">Aegis Vision</h1>
            <div className="flex items-center gap-2 text-[10px] font-mono text-zinc-500 uppercase tracking-[0.2em]">
              <span className="w-2 h-2 rounded-full bg-green-500 animate-pulse" />
              Neural Link Active // v4.0.2
            </div>
          </div>
        </div>

        <div className="hidden lg:flex items-center gap-8">
          <div className="flex flex-col items-end">
            <span className="text-[10px] text-zinc-500 uppercase font-bold">Processing Latency</span>
            <span className="text-xl font-mono text-green-400">{stats.latency}ms</span>
          </div>
          <div className="w-px h-10 bg-white/10" />
          <div className="flex flex-col items-end">
            <span className="text-[10px] text-zinc-500 uppercase font-bold">Engine Load</span>
            <span className="text-xl font-mono text-green-400">{Math.min(100, Math.round(stats.latency * 1.5))}%</span>
          </div>
        </div>
      </header>

      <main className="flex-1 grid grid-cols-1 lg:grid-cols-4 gap-8 max-h-[80vh]">
        {/* Left Sidebar: Stats & Info */}
        <aside className="hidden lg:flex flex-col gap-6">
          <div className="p-6 rounded-3xl glass-panel border-l-4 border-l-green-500">
            <h2 className="text-xs font-bold uppercase tracking-widest text-zinc-400 mb-4 flex items-center gap-2">
              <Activity className="w-4 h-4" /> Telemetry
            </h2>
            <div className="space-y-4">
              <div className="flex justify-between items-end">
                <span className="text-xs text-zinc-500 font-mono">FRAME_RATE</span>
                <span className="text-lg font-mono text-green-500">{stats.fps} FPS</span>
              </div>
              <div className="w-full h-1 bg-white/5 rounded-full overflow-hidden">
                <motion.div 
                  className="h-full bg-green-500"
                  animate={{ width: `${(stats.fps / 60) * 100}%` }}
                />
              </div>
              <div className="flex justify-between items-end">
                <span className="text-xs text-zinc-500 font-mono">OBJECT_COUNT</span>
                <span className="text-lg font-mono text-green-500">{stats.objects}</span>
              </div>
            </div>
          </div>

          <div className="flex-1 p-6 rounded-3xl glass-panel overflow-hidden flex flex-col">
            <h2 className="text-xs font-bold uppercase tracking-widest text-zinc-400 mb-4 flex items-center gap-2">
              <History className="w-4 h-4" /> Log_History
            </h2>
            <div className="flex-1 overflow-y-auto space-y-3 pr-2 scrollbar-hide">
              <AnimatePresence initial={false}>
                {history.map((item) => (
                  <motion.div
                    key={item.id}
                    initial={{ x: -20, opacity: 0 }}
                    animate={{ x: 0, opacity: 1 }}
                    className="p-3 rounded-xl bg-white/5 border border-white/5 flex items-center justify-between group hover:bg-green-500/10 transition-colors"
                  >
                    <div>
                      <div className="text-xs font-bold text-green-400 uppercase">{item.class}</div>
                      <div className="text-[10px] text-zinc-500 font-mono">
                        {item.timestamp.toLocaleTimeString([], { hour12: false })}
                      </div>
                    </div>
                    <div className="text-[10px] font-mono text-zinc-400 opacity-0 group-hover:opacity-100 transition-opacity">
                      CONF_{Math.round(item.score * 100)}%
                    </div>
                  </motion.div>
                ))}
              </AnimatePresence>
            </div>
          </div>
        </aside>

        {/* Center: Main Viewport */}
        <div className="lg:col-span-3 flex flex-col gap-6">
          <div className="relative flex-1 rounded-[2.5rem] overflow-hidden bg-black border-2 border-white/10 glow-border group">
            <AnimatePresence>
              {(isLoading || (!isCameraActive && !error)) && (
                <motion.div 
                  initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
                  className="absolute inset-0 z-50 bg-zinc-950 flex flex-col items-center justify-center gap-6"
                >
                  <div className="relative">
                    <Loader2 className="w-16 h-16 text-green-500 animate-spin" />
                    <Cpu className="w-6 h-6 text-green-500 absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2" />
                  </div>
                  <div className="text-center">
                    <p className="text-lg font-bold tracking-tighter uppercase italic glow-text">Syncing Neural Core</p>
                    <p className="text-xs text-zinc-500 font-mono mt-2">Establishing secure hardware link...</p>
                  </div>
                </motion.div>
              )}
            </AnimatePresence>

            {/* Video Feed */}
            <video ref={videoRef} autoPlay playsInline muted className="w-full h-full object-cover" />
            <canvas ref={canvasRef} className="absolute inset-0 w-full h-full pointer-events-none z-10" />
            
            {/* Overlay FX */}
            <div className="absolute inset-0 pointer-events-none z-20">
              <div className="scanline" />
              <div className="absolute inset-0 bg-[radial-gradient(circle_at_center,transparent_0%,rgba(0,0,0,0.4)_100%)]" />
              
              {/* Corner Accents */}
              <div className="absolute top-8 left-8 w-12 h-12 border-t-2 border-l-2 border-green-500/50" />
              <div className="absolute top-8 right-8 w-12 h-12 border-t-2 border-r-2 border-green-500/50" />
              <div className="absolute bottom-8 left-8 w-12 h-12 border-b-2 border-l-2 border-green-500/50" />
              <div className="absolute bottom-8 right-8 w-12 h-12 border-b-2 border-r-2 border-green-500/50" />
            </div>

            {/* Viewport Controls */}
            <div className="absolute bottom-8 left-1/2 -translate-x-1/2 flex items-center gap-4 z-30 opacity-0 group-hover:opacity-100 transition-opacity duration-300">
              <button 
                onClick={() => setIsScanning(!isScanning)}
                className={cn(
                  "px-6 py-3 rounded-2xl font-bold text-xs uppercase tracking-widest transition-all flex items-center gap-2",
                  isScanning ? "bg-green-500 text-black" : "bg-zinc-800 text-zinc-400"
                )}
              >
                {isScanning ? <Zap className="w-4 h-4" /> : <RefreshCcw className="w-4 h-4" />}
                {isScanning ? "Scanning" : "Paused"}
              </button>
              
              <button 
                onClick={takeSnapshot}
                className="p-4 rounded-2xl glass-panel hover:bg-white/10 transition-all active:scale-90"
                title="Save Snapshot"
              >
                <Camera className="w-6 h-6" />
              </button>

              <button 
                onClick={switchCamera}
                className="p-4 rounded-2xl glass-panel hover:bg-white/10 transition-all"
                title="Rotate Feed"
              >
                <RefreshCcw className="w-6 h-6" />
              </button>

              <button 
                onClick={() => document.documentElement.requestFullscreen()}
                className="p-4 rounded-2xl glass-panel hover:bg-white/10 transition-all"
                title="Full Immersion"
              >
                <Maximize2 className="w-6 h-6" />
              </button>
            </div>
          </div>

          {/* Bottom Info Cards */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <div className="p-4 rounded-2xl glass-panel flex items-center gap-4">
              <div className="w-10 h-10 rounded-xl bg-green-500/10 flex items-center justify-center">
                <Cpu className="text-green-500 w-5 h-5" />
              </div>
              <div>
                <div className="text-[10px] text-zinc-500 font-bold uppercase">Processor</div>
                <div className="text-sm font-mono">MobileNet_V2</div>
              </div>
            </div>
            <div className="p-4 rounded-2xl glass-panel flex items-center gap-4">
              <div className="w-10 h-10 rounded-xl bg-green-500/10 flex items-center justify-center">
                <Download className="text-green-500 w-5 h-5" />
              </div>
              <div>
                <div className="text-[10px] text-zinc-500 font-bold uppercase">Data Stream</div>
                <div className="text-sm font-mono">Local_Encrypted</div>
              </div>
            </div>
            <div className="p-4 rounded-2xl glass-panel flex items-center gap-4">
              <div className="w-10 h-10 rounded-xl bg-green-500/10 flex items-center justify-center">
                <ShieldAlert className="text-green-500 w-5 h-5" />
              </div>
              <div>
                <div className="text-[10px] text-zinc-500 font-bold uppercase">Security</div>
                <div className="text-sm font-mono">Zero_Cloud_Leak</div>
              </div>
            </div>
          </div>
        </div>
      </main>

      {/* Error Toast */}
      <AnimatePresence>
        {error && (
          <motion.div 
            initial={{ y: 100 }} animate={{ y: 0 }} exit={{ y: 100 }}
            className="fixed bottom-8 left-1/2 -translate-x-1/2 z-[100] px-6 py-4 bg-red-500 text-white rounded-2xl shadow-2xl flex items-center gap-4"
          >
            <ShieldAlert className="w-6 h-6" />
            <div className="font-bold">{error}</div>
            <button onClick={() => window.location.reload()} className="p-2 bg-white/20 rounded-lg">
              <RefreshCcw className="w-4 h-4" />
            </button>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}

interface HistoryItem {
  id: string;
  class: string;
  timestamp: Date;
  score: number;
}

// Simple smoothing for bounding boxes
const smoothBox = (prev: number[], next: number[], factor: number = 0.6) => {
  if (!prev) return next;
  return next.map((val, i) => prev[i] * (1 - factor) + val * factor);
};
