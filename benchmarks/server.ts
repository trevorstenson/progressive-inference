import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));

export const PORT = 8787;
export const ROOT_DIR = path.resolve(__dirname);

const MIME_TYPES: Record<string, string> = {
  '.safetensors': 'application/octet-stream',
  '.json': 'application/json',
  '.html': 'text/html',
  '.js': 'application/javascript',
  '.mjs': 'application/javascript',
  '.css': 'text/css',
  '.wasm': 'application/wasm',
};

export interface ServerOptions {
  /**
   * Enable COOP/COEP headers for cross-origin isolation.
   * - true: COOP: same-origin + COEP: require-corp (strictest)
   * - 'credentialless': COOP: same-origin + COEP: credentialless (allows CDN resources)
   * - false: no cross-origin isolation headers
   */
  crossOriginIsolation?: boolean | 'credentialless';
}

export function createServer(
  rootDir: string = ROOT_DIR,
  port: number = PORT,
  options: ServerOptions = {},
): http.Server {
  const { crossOriginIsolation = true } = options;
  const server = http.createServer((req, res) => {
    if (req.method !== 'GET' && req.method !== 'HEAD') {
      res.writeHead(405);
      res.end('Method Not Allowed');
      return;
    }

    const url = new URL(req.url || '/', `http://localhost:${port}`);
    const decodedPath = decodeURIComponent(url.pathname);
    const filePath = path.join(rootDir, decodedPath);

    // Prevent path traversal
    if (!filePath.startsWith(rootDir)) {
      res.writeHead(403);
      res.end('Forbidden');
      return;
    }

    let stat: fs.Stats;
    try {
      stat = fs.statSync(filePath);
    } catch {
      res.writeHead(404);
      res.end('Not Found');
      return;
    }

    if (!stat.isFile()) {
      res.writeHead(404);
      res.end('Not Found');
      return;
    }

    const ext = path.extname(filePath);
    const contentType = MIME_TYPES[ext] || 'application/octet-stream';

    // Required headers
    res.setHeader('Accept-Ranges', 'bytes');
    res.setHeader('Access-Control-Allow-Origin', '*');
    if (crossOriginIsolation) {
      res.setHeader('Cross-Origin-Opener-Policy', 'same-origin');
      res.setHeader(
        'Cross-Origin-Embedder-Policy',
        crossOriginIsolation === 'credentialless' ? 'credentialless' : 'require-corp',
      );
    }

    const rangeHeader = req.headers.range;

    if (rangeHeader) {
      const match = rangeHeader.match(/^bytes=(\d+)-(\d*)$/);
      if (!match) {
        res.writeHead(416, { 'Content-Range': `bytes */${stat.size}` });
        res.end();
        return;
      }

      const start = parseInt(match[1], 10);
      const end = match[2] ? parseInt(match[2], 10) : stat.size - 1;

      if (start >= stat.size || end >= stat.size || start > end) {
        res.writeHead(416, { 'Content-Range': `bytes */${stat.size}` });
        res.end();
        return;
      }

      const chunkSize = end - start + 1;

      res.writeHead(206, {
        'Content-Type': contentType,
        'Content-Range': `bytes ${start}-${end}/${stat.size}`,
        'Content-Length': chunkSize,
      });

      if (req.method === 'HEAD') {
        res.end();
        return;
      }

      fs.createReadStream(filePath, { start, end }).pipe(res);
    } else {
      res.writeHead(200, {
        'Content-Type': contentType,
        'Content-Length': stat.size,
      });

      if (req.method === 'HEAD') {
        res.end();
        return;
      }

      fs.createReadStream(filePath).pipe(res);
    }
  });

  return server;
}

export function startServer(rootDir?: string, port?: number): http.Server {
  const server = createServer(rootDir, port);
  const actualPort = port || PORT;
  server.listen(actualPort, () => {
    console.log(`Benchmark server listening on http://localhost:${actualPort}`);
    console.log(`Serving files from ${rootDir || ROOT_DIR}`);
  });
  return server;
}

// Auto-start when run directly
const isDirectExecution =
  process.argv[1] &&
  (path.resolve(process.argv[1]) === fileURLToPath(import.meta.url) ||
    path.resolve(process.argv[1]) === fileURLToPath(import.meta.url).replace(/\.ts$/, '.js'));

if (isDirectExecution) {
  startServer();
}
