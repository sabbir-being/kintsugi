export const REPO_URL = 'https://github.com/sabbir-being/kintsugi';

const icon = { width: 28, height: 28, viewBox: '0 0 24 24', fill: 'none', stroke: 'currentColor', strokeWidth: 1.6, strokeLinecap: 'round', strokeLinejoin: 'round' } as const;

const FIXES = [
  {
    title: 'Cracks and scratches',
    text: 'Finds cracks, scratches, creases and flaking, then fills them in at the photo’s own resolution.',
    svg: (
      <svg {...icon} aria-hidden="true">
        <rect x="3" y="4" width="18" height="16" rx="2" />
        <path d="M13 4l-2 5 3 3-2 4 1 4" />
      </svg>
    ),
  },
  {
    title: 'Faded faces',
    text: 'Rebuilds every face with GFPGAN. A strength slider keeps it close to the person.',
    svg: (
      <svg {...icon} aria-hidden="true">
        <circle cx="12" cy="9" r="4" />
        <path d="M4.5 20c1.5-3.5 4.3-5 7.5-5s6 1.5 7.5 5" />
        <path d="M17.5 3.5l1 1.5 1.5 1-1.5 1-1 1.5-1-1.5-1.5-1 1.5-1z" />
      </svg>
    ),
  },
  {
    title: 'Small prints',
    text: 'Enlarges the whole photo 2× or 4× with Real-ESRGAN, ready to print again.',
    svg: (
      <svg {...icon} aria-hidden="true">
        <rect x="3" y="12" width="9" height="9" rx="1.5" />
        <path d="M14 3h7v7M21 3l-8 8" />
      </svg>
    ),
  },
  {
    title: 'Black and white',
    text: 'Adds colour with DDColor. Only the colour is new, every detail stays your photo’s.',
    svg: (
      <svg {...icon} aria-hidden="true">
        <path d="M12 3a9 9 0 1 0 0 18c1.2 0 2-.8 2-2 0-.6-.3-1-.6-1.4-.3-.4-.5-.8-.5-1.3 0-1.1.9-1.8 2-1.8H17a4 4 0 0 0 4-4c0-4.2-4-7.5-9-7.5z" />
        <circle cx="7.5" cy="11" r="1" />
        <circle cx="10.5" cy="7" r="1" />
        <circle cx="15" cy="7.5" r="1" />
      </svg>
    ),
  },
];

const PRIVATE = [
  { title: 'Runs on your device', text: 'The AI works inside your browser, on your graphics chip when there is one. Nothing is uploaded.' },
  { title: 'No account, no watermark', text: 'Free with no sign-up, no limits and no logo on your photos. Save at full size as JPG or PNG.' },
  { title: 'Works offline', text: 'The models download once and stay in your browser, so it keeps working without a connection.' },
];

const FAQ = [
  {
    q: 'Is it really free?',
    a: 'Yes. There is no server doing the work, so there is nothing to charge for. The AI runs on your own device.',
  },
  {
    q: 'Are my photos uploaded anywhere?',
    a: 'No. Your photo is read and restored inside this page. Only the AI models are downloaded, from our file host, never your pictures.',
  },
  {
    q: 'Why is the first download so big?',
    a: 'Each AI model is downloaded once, then kept: about 260 MB for crack repair and faces, 491 MB more for colour. The app asks before any big download, so you can wait for Wi-Fi.',
  },
  {
    q: 'Will the face still look like them?',
    a: 'Usually close, but a restored face is the AI’s best guess, not a record. Use the face strength slider and the before and after view, and keep your original.',
  },
  {
    q: 'Which browsers and phones work?',
    a: 'Chrome and Edge on a computer are fastest, because they can use your graphics chip. Other browsers use the processor, which works but is slower. Phones can repair cracks, restore faces and enlarge, more slowly; adding colour needs a computer, because the colour model needs more memory than a phone gives one page.',
  },
  {
    q: 'Can I use it for paid work?',
    a: 'The app is MIT licensed, but the face restorer contains parts that don’t allow commercial use. See the licences below before using results commercially.',
  },
];

export function GitHubIcon({ size = 16 }: { size?: number }) {
  return (
    <svg viewBox="0 0 24 24" width={size} height={size} aria-hidden="true" fill="currentColor">
      <path d="M12 .5a11.5 11.5 0 0 0-3.64 22.41c.58.1.79-.25.79-.56v-2c-3.2.7-3.88-1.37-3.88-1.37-.53-1.33-1.28-1.69-1.28-1.69-1.05-.71.08-.7.08-.7 1.16.08 1.77 1.19 1.77 1.19 1.03 1.77 2.7 1.26 3.36.96.1-.75.4-1.26.73-1.55-2.56-.29-5.25-1.28-5.25-5.7 0-1.26.45-2.29 1.19-3.1-.12-.29-.52-1.46.11-3.05 0 0 .97-.31 3.17 1.18a11 11 0 0 1 5.77 0c2.2-1.49 3.17-1.18 3.17-1.18.63 1.59.23 2.76.11 3.05.74.81 1.19 1.84 1.19 3.1 0 4.43-2.7 5.4-5.27 5.69.41.36.78 1.06.78 2.14v3.17c0 .31.21.67.8.56A11.5 11.5 0 0 0 12 .5z" />
    </svg>
  );
}

/** What Kintsugi fixes, why it's private, that it's open source, and common questions. */
export function HomeSections() {
  return (
    <div className="home">
      <section className="home-block" aria-labelledby="fixes-title">
        <h2 id="fixes-title">What it fixes</h2>
        <ul className="fixes">
          {FIXES.map((f) => (
            <li key={f.title}>
              <span className="fix-icon">{f.svg}</span>
              <h3>{f.title}</h3>
              <p>{f.text}</p>
            </li>
          ))}
        </ul>
      </section>

      <section className="home-block split" aria-labelledby="private-title">
        <div>
          <h2 id="private-title">Private by design</h2>
          <p className="block-lede">Old family photos are personal. Kintsugi never sees them: everything happens on the device in your hand.</p>
        </div>
        <ul className="points">
          {PRIVATE.map((p) => (
            <li key={p.title}>
              <svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true"><path d="M5 12.5l4.5 4.5L19 7.5" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" /></svg>
              <div>
                <h3>{p.title}</h3>
                <p>{p.text}</p>
              </div>
            </li>
          ))}
        </ul>
      </section>

      <section className="home-block oss" aria-labelledby="oss-title">
        <div>
          <h2 id="oss-title">Open source</h2>
          <p className="block-lede">
            The whole app is on GitHub under the MIT licence. Read how it works, run it on your own computer, or help make it better.
          </p>
          <p className="built">Built on ONNX Runtime Web, GFPGAN, Real-ESRGAN, DDColor, MI-GAN, YuNet and Microsoft’s Bringing Old Photos Back to Life.</p>
        </div>
        <a className="btn gold oss-link" href={REPO_URL} target="_blank" rel="noreferrer">
          <GitHubIcon size={18} />
          View on GitHub
        </a>
      </section>

      <section className="home-block" aria-labelledby="faq-title">
        <h2 id="faq-title">Questions</h2>
        <div className="faq">
          {/* Two separate columns, so opening one answer doesn't stretch its neighbour. */}
          {[FAQ.slice(0, Math.ceil(FAQ.length / 2)), FAQ.slice(Math.ceil(FAQ.length / 2))].map((col, i) => (
            <div className="faq-col" key={i}>
              {col.map((f) => (
                <details key={f.q}>
                  <summary>{f.q}</summary>
                  <p>{f.a}</p>
                </details>
              ))}
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
