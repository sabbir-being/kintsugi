import { useEffect, useRef, useState } from 'react';

interface Props {
  before: string;
  after: string;
  width: number;
  height: number;
  alt: string;
}

/**
 * Before and after of a sample photo on the home page, with the same gold seam as the app.
 * The seam sweeps once when it comes into view, then the visitor can drag it.
 */
export function SampleCompare({ before, after, width, height, alt }: Props) {
  const boxRef = useRef<HTMLDivElement>(null);
  const [pos, setPos] = useState(50);
  const dragging = useRef(false);
  const touched = useRef(false);

  useEffect(() => {
    const box = boxRef.current;
    if (!box || window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;
    let frame = 0;
    const sweep = () => {
      const start = performance.now();
      const step = (t: number) => {
        if (touched.current) return;
        const k = Math.min(1, (t - start) / 2400);
        // One smooth swing: 50 -> 88 -> 12 -> 50.
        setPos(50 + 38 * Math.sin(k * Math.PI * 2));
        if (k < 1) frame = requestAnimationFrame(step);
      };
      frame = requestAnimationFrame(step);
    };
    const seen = new IntersectionObserver(([entry]) => {
      if (entry.isIntersecting) {
        seen.disconnect();
        setTimeout(sweep, 400);
      }
    }, { threshold: 0.6 });
    seen.observe(box);
    return () => {
      seen.disconnect();
      cancelAnimationFrame(frame);
    };
  }, []);

  const move = (clientX: number) => {
    const r = boxRef.current!.getBoundingClientRect();
    setPos(Math.min(100, Math.max(0, ((clientX - r.left) / r.width) * 100)));
  };

  return (
    <div
      ref={boxRef}
      className="compare sample"
      style={{ aspectRatio: `${width} / ${height}` }}
      onPointerDown={(e) => {
        touched.current = true;
        dragging.current = true;
        (e.target as HTMLElement).setPointerCapture?.(e.pointerId);
        move(e.clientX);
      }}
      onPointerMove={(e) => dragging.current && move(e.clientX)}
      onPointerUp={() => (dragging.current = false)}
      onPointerCancel={() => (dragging.current = false)}
    >
      <img className="layer" src={before} alt={`${alt}, before`} width={width} height={height} draggable={false} />
      <div className="layer after" style={{ clipPath: `inset(0 0 0 ${pos}%)` }}>
        <img className="layer" src={after} alt={`${alt}, after Kintsugi`} width={width} height={height} draggable={false} />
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
          touched.current = true;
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
