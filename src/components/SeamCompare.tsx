import { useEffect, useRef, useState } from 'react';

interface Props {
  before: ImageBitmap | ImageData;
  base: ImageData;
  restored: ImageData;
  strength: number; // 0..1
}

function draw(canvas: HTMLCanvasElement | null, img: ImageBitmap | ImageData, w: number, h: number) {
  if (!canvas) return;
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d')!;
  if (img instanceof ImageData) {
    if (img.width === w && img.height === h) {
      ctx.putImageData(img, 0, 0);
      return;
    }
    const tmp = new OffscreenCanvas(img.width, img.height);
    tmp.getContext('2d')!.putImageData(img, 0, 0);
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(tmp, 0, 0, w, h);
  } else {
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(img, 0, 0, w, h);
  }
}

/**
 * Before and after view. The divider is a thin gold seam, like a kintsugi repair,
 * that the user drags across the photo.
 */
export function SeamCompare({ before, base, restored, strength }: Props) {
  const beforeRef = useRef<HTMLCanvasElement>(null);
  const baseRef = useRef<HTMLCanvasElement>(null);
  const restoredRef = useRef<HTMLCanvasElement>(null);
  const boxRef = useRef<HTMLDivElement>(null);
  const [pos, setPos] = useState(50);
  const dragging = useRef(false);

  useEffect(() => {
    draw(beforeRef.current, before, base.width, base.height);
    draw(baseRef.current, base, base.width, base.height);
    draw(restoredRef.current, restored, base.width, base.height);
  }, [before, base, restored]);

  const move = (clientX: number) => {
    const r = boxRef.current!.getBoundingClientRect();
    setPos(Math.min(100, Math.max(0, ((clientX - r.left) / r.width) * 100)));
  };

  return (
    <div
      ref={boxRef}
      className="compare"
      style={{ aspectRatio: `${base.width} / ${base.height}` }}
      onPointerDown={(e) => {
        dragging.current = true;
        (e.target as HTMLElement).setPointerCapture?.(e.pointerId);
        move(e.clientX);
      }}
      onPointerMove={(e) => dragging.current && move(e.clientX)}
      onPointerUp={() => (dragging.current = false)}
      onPointerCancel={() => (dragging.current = false)}
    >
      <canvas ref={beforeRef} className="layer" aria-label="Original photo" />
      <div className="layer after" style={{ clipPath: `inset(0 0 0 ${pos}%)` }}>
        <canvas ref={baseRef} className="layer" />
        <canvas ref={restoredRef} className="layer" style={{ opacity: strength }} aria-label="Restored photo" />
      </div>
      <span className="tag tag-before">Before</span>
      <span className="tag tag-after">After</span>
      <div
        className="seam"
        style={{ left: `${pos}%` }}
        role="slider"
        tabIndex={0}
        aria-label="Move the divider between before and after"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(pos)}
        onKeyDown={(e) => {
          if (e.key === 'ArrowLeft') setPos((p) => Math.max(0, p - 2));
          if (e.key === 'ArrowRight') setPos((p) => Math.min(100, p + 2));
        }}
      >
        <svg className="seam-line" viewBox="0 0 12 100" preserveAspectRatio="none" aria-hidden="true">
          <polyline points="6,0 4,9 8,17 5,26 7,34 3,43 8,52 5,61 7,70 4,79 8,88 6,100" />
        </svg>
        <span className="seam-knob" aria-hidden="true">
          <svg viewBox="0 0 24 24" width="18" height="18"><path d="M9 6l-5 6 5 6M15 6l5 6-5 6" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" /></svg>
        </span>
      </div>
    </div>
  );
}
