export function Logo({ size = 36 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 512 512" aria-hidden="true">
      <rect x="112" y="112" width="288" height="288" rx="10" fill="#F3EDE2" />
      <rect x="140" y="140" width="232" height="232" rx="4" fill="#3A322A" />
      <path d="M112 112h120L112 232z" fill="#C8A24A" opacity=".9" />
      <path d="M400 400H280l120-120z" fill="#C8A24A" opacity=".9" />
      <path d="M188 112l26 58-22 34 40 46-18 52 36 48-6 62" fill="none" stroke="#C8A24A" strokeWidth="12" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}
