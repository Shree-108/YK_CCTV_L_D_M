/** @type {import('next').NextConfig} */
const nextConfig = {
  // deploy/start-ldm.ps1 builds the demo into its own folder so it never touches a running `next dev` (.next)
  distDir: process.env.NEXT_DIST_DIR || '.next',
  // Served at http://<host>/ldm behind Nginx (deploy/nginx/yk-cctv.conf). Keep equal to frontend/lib/paths.ts.
  basePath: '/ldm',
  // The browser calls the API same-origin at /ldm-api/... In production Nginx answers those requests before they
  // reach Next.js; this rewrite only serves them when Next.js is used directly (npm run dev, the Windows launchers).
  // LDM_API_ORIGIN is read on the server at build/start time only; it never reaches the browser.
  // Two-page app (owner brief 2026-12-08): Analysis (/) and Result (/result). Every earlier page redirects to one of
  // them, so no retired page (with technical or version details) is reachable. The pages stay in the code.
  async redirects() {
    const toResult = ['/checks', '/alerts', '/results', '/reports', '/history', '/analytics']
    const toAnalysis = ['/detect/:path*', '/upload', '/system', '/settings', '/cameras', '/live', '/live-cctv', '/help',
      '/test-lab', '/model-lab', '/models', '/experiments', '/evaluation', '/datasets', '/ground-truth',
      '/hard-examples', '/labeling', '/voice', '/voice/:path*']
    return [
      ...toResult.map((source) => ({ source, destination: '/result', permanent: false })),
      ...toAnalysis.map((source) => ({ source, destination: '/', permanent: false })),
    ]
  },
  async rewrites() {
    const api = (process.env.LDM_API_ORIGIN || 'http://127.0.0.1:8000').replace(/\/$/, '')
    return [{ source: '/ldm-api/:path*', destination: `${api}/:path*`, basePath: false }]
  },
  experimental: {
    // The /ldm-api rewrite above forwards request bodies through Next.js, which silently cuts them at this limit
    // (default 10 MB). A cut video upload reaches FastAPI incomplete and the browser gets HTTP 500, so allow the
    // API's own video limit (MAX_VIDEO_UPLOAD_MB, default 500) plus room for the other multipart form fields.
    // The API still enforces the real limit. Nginx does not use this path (it sends /ldm-api/ straight to the API).
    proxyClientMaxBodySize: `${(Number(process.env.MAX_VIDEO_UPLOAD_MB) || 500) + 5}mb`,
  },
  typescript: {
    ignoreBuildErrors: false,
  },
  images: {
    unoptimized: true,
  },
}

export default nextConfig
