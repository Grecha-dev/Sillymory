/**
 * Sillymory — SillyTavern Server Plugin (`/api/plugins/sillymory/*`).
 *
 * Disk layout (`<DATA_ROOT>/default-user/sillymory/`):
 *   - `chats/<chatId>/*.md`           — Per-chat Markdown memories (isolated RP timelines)
 *   - `chats/<chatId>/_sillymory/`    — Hidden sidecar folder (`vectors.json`, `journal.json`, `guard.json`)
 *   - `characters/<charId>/*.md`      — Optional shared character lore vault (Obsidian-ready!)
 *   - `characters/<charId>/_sillymory/`
 *
 * Also exposes `/proxy` so the browser extension can call any custom Decision / Embedding / Archivist
 * proxy endpoint without CORS headaches and optionally inject keys directly from SillyTavern's `secrets.json`.
 */

import fs from 'node:fs';
import path from 'node:path';

export const info = {
    id: 'sillymory',
    name: 'Sillymory',
    description: 'Disk Markdown vault, vector cache, undo journal, and CORS-free API proxy for Sillymory.',
};

const MAX_FILES_PER_SCOPE = 1000;
const MAX_FILE_BYTES = 512 * 1024;
const SIDECAR_DIR = '_sillymory';

export function resolveStorageRoot(customRoot = '') {
    if (customRoot) return customRoot;
    const dataRoot = globalThis.DATA_ROOT ?? path.join(process.cwd(), 'data');
    return path.join(dataRoot, 'default-user', 'sillymory');
}

export function resolveScopeDir(rootDir, scope, scopeId) {
    const bucket = scope === 'character' ? 'characters' : 'chats';
    if (typeof scopeId !== 'string' || !scopeId.trim()) return null;
    const clean = scopeId.trim().replace(/[^\p{L}\p{N} _().\-@]/gu, '_').slice(0, 110);
    if (!clean || clean === '.' || clean === '..' || clean.includes('..')) return null;
    return path.join(rootDir, bucket, clean);
}

export function sanitizeMdName(name) {
    if (typeof name !== 'string') return null;
    let trimmed = name.trim();
    if (!trimmed || trimmed.length > 90) return null;
    if (!trimmed.toLowerCase().endsWith('.md')) trimmed += '.md';
    if (trimmed.includes('..') || trimmed.includes('/') || trimmed.includes('\\')) return null;
    if (!/^[\p{L}\p{N} _().\-]+\.md$/u.test(trimmed)) return null;
    return trimmed;
}

function ensureDir(dir) {
    fs.mkdirSync(dir, { recursive: true });
}

function atomicWriteUtf8(targetPath, content) {
    ensureDir(path.dirname(targetPath));
    const tmp = `${targetPath}.tmp_${process.pid}_${Date.now()}`;
    fs.writeFileSync(tmp, content, 'utf8');
    fs.renameSync(tmp, targetPath);
}

function readJsonSafe(filePath, fallback) {
    try {
        if (!fs.existsSync(filePath)) return fallback;
        return JSON.parse(fs.readFileSync(filePath, 'utf8'));
    } catch {
        return fallback;
    }
}

function findSecretFromTavern({ secretId, secretKeyId }) {
    try {
        const dataRoot = globalThis.DATA_ROOT ?? path.join(process.cwd(), 'data');
        const secretsPath = path.join(dataRoot, 'default-user', 'secrets.json');
        if (!fs.existsSync(secretsPath)) return '';
        const secrets = JSON.parse(fs.readFileSync(secretsPath, 'utf8'));
        if (secretId) {
            for (const arr of Object.values(secrets)) {
                if (!Array.isArray(arr)) continue;
                const hit = arr.find(x => x && x.id === secretId && x.value);
                if (hit) return String(hit.value);
            }
            if (/^api_key_/i.test(secretId)) secretKeyId = secretId;
        }
        if (secretKeyId) {
            const arr = Array.isArray(secrets[secretKeyId]) ? secrets[secretKeyId] : [];
            const active = arr.find(x => x && x.active && x.value) ?? arr.find(x => x && x.value);
            return String(active?.value ?? '');
        }
        if (typeof secrets[secretKeyId] === 'string') return secrets[secretKeyId];
    } catch {
        /* ignore */
    }
    return '';
}

function bad(res, message, status = 400) {
    return res.status(status).json({ ok: false, error: message });
}

export async function init(router, options = {}) {
    const rootDir = resolveStorageRoot(options.storageRoot);
    ensureDir(rootDir);

    router.get('/ping', (_req, res) => {
        return res.json({
            ok: true,
            plugin: 'sillymory',
            version: '1.1.0',
            storageRoot: rootDir,
        });
    });

    /** Return all `.md` files in a scope in one fast round-trip (including `versions` map). */
    router.post('/bundle', (req, res) => {
        const dir = resolveScopeDir(rootDir, req.body?.scope, req.body?.scopeId);
        if (!dir) return bad(res, 'Invalid scope or scopeId');

        const files = {};
        const versions = {};
        if (fs.existsSync(dir)) {
            for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
                if (!entry.isFile() || !entry.name.toLowerCase().endsWith('.md')) continue;
                try {
                    const full = path.join(dir, entry.name);
                    const st = fs.statSync(full);
                    versions[entry.name] = `${Math.trunc(st.mtimeMs)}:${st.size}`;
                    files[entry.name] = fs.readFileSync(full, 'utf8');
                } catch {
                    /* skip unreadable file */
                }
            }
        }
        return res.json({ ok: true, scopeDir: dir, files, versions });
    });

    /**
     * Incremental delta sync for large vaults (500–5,000+ `.md` files):
     * Inspects `fs.statSync` metadata ONLY without reading unchanged file bodies!
     * Returns ONLY added/modified file contents (`changed`) and removed names (`deleted`).
     */
    router.post('/bundle-delta', (req, res) => {
        const dir = resolveScopeDir(rootDir, req.body?.scope, req.body?.scopeId);
        if (!dir) return bad(res, 'Invalid scope or scopeId');

        const known = (req.body?.knownVersions && typeof req.body.knownVersions === 'object')
            ? req.body.knownVersions
            : {};

        const changed = {};
        const versions = {};
        const seenOnDisk = new Set();

        if (fs.existsSync(dir)) {
            for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
                if (!entry.isFile() || !entry.name.toLowerCase().endsWith('.md')) continue;
                try {
                    const full = path.join(dir, entry.name);
                    const st = fs.statSync(full);
                    const ver = `${Math.trunc(st.mtimeMs)}:${st.size}`;
                    seenOnDisk.add(entry.name);
                    versions[entry.name] = ver;
                    if (known[entry.name] !== ver) {
                        changed[entry.name] = fs.readFileSync(full, 'utf8');
                    }
                } catch {
                    /* skip unreadable file */
                }
            }
        }

        const deleted = Object.keys(known).filter(name => !seenOnDisk.has(name));
        const unchanged = Object.keys(changed).length === 0 && deleted.length === 0;
        return res.json({
            ok: true,
            scopeDir: dir,
            unchanged,
            changed,
            deleted,
            versions,
        });
    });

    /** Atomically apply batch writes & deletions of `.md` files. */
    router.post('/batch-write', (req, res) => {
        const dir = resolveScopeDir(rootDir, req.body?.scope, req.body?.scopeId);
        if (!dir) return bad(res, 'Invalid scope or scopeId');
        ensureDir(dir);

        const changed = Array.isArray(req.body?.changedFiles) ? req.body.changedFiles : [];
        const deleted = Array.isArray(req.body?.deletedFiles) ? req.body.deletedFiles : [];

        const existingCount = fs.existsSync(dir)
            ? fs.readdirSync(dir).filter(f => f.toLowerCase().endsWith('.md')).length
            : 0;
        if (existingCount + changed.length > MAX_FILES_PER_SCOPE) {
            return bad(res, `File limit exceeded (>${MAX_FILES_PER_SCOPE})`);
        }

        const written = [];
        const versions = {};
        for (const item of changed) {
            const name = sanitizeMdName(item?.fileName);
            if (!name) return bad(res, `Invalid markdown filename: ${item?.fileName}`);
            const content = String(item?.content ?? '');
            if (Buffer.byteLength(content, 'utf8') > MAX_FILE_BYTES) {
                return bad(res, `File ${name} exceeds ${MAX_FILE_BYTES} bytes`);
            }
            const target = path.join(dir, name);
            atomicWriteUtf8(target, content);
            try {
                const st = fs.statSync(target);
                versions[name] = `${Math.trunc(st.mtimeMs)}:${st.size}`;
            } catch { /* ignore */ }
            written.push(name);
        }

        const removed = [];
        for (const rawDel of deleted) {
            const name = sanitizeMdName(rawDel);
            if (!name) continue;
            const target = path.join(dir, name);
            if (fs.existsSync(target)) {
                fs.unlinkSync(target);
                removed.push(name);
            }
        }

        return res.json({ ok: true, written, removed, versions });
    });

    /** Read sidecar state (`vectors.json`, `journal.json`, `guard.json`). */
    router.post('/state-read', (req, res) => {
        const dir = resolveScopeDir(rootDir, req.body?.scope, req.body?.scopeId);
        if (!dir) return bad(res, 'Invalid scope or scopeId');
        const sidecar = path.join(dir, SIDECAR_DIR);

        return res.json({
            ok: true,
            vectorCache: readJsonSafe(path.join(sidecar, 'vectors.json'), { modelSignature: '', vectors: {} }),
            journal: readJsonSafe(path.join(sidecar, 'journal.json'), []),
            guardState: readJsonSafe(path.join(sidecar, 'guard.json'), { lockMap: {}, recentLineages: [] }),
            hideState: readJsonSafe(path.join(sidecar, 'hide.json'), { evacuatedUpTo: -1, batches: [] }),
        });
    });

    /** Write sidecar state (`vectors.json`, `journal.json`, `guard.json`). */
    router.post('/state-write', (req, res) => {
        const dir = resolveScopeDir(rootDir, req.body?.scope, req.body?.scopeId);
        if (!dir) return bad(res, 'Invalid scope or scopeId');
        const sidecar = path.join(dir, SIDECAR_DIR);
        ensureDir(sidecar);

        if (req.body?.vectorCache !== undefined) {
            atomicWriteUtf8(path.join(sidecar, 'vectors.json'), JSON.stringify(req.body.vectorCache));
        }
        if (req.body?.journal !== undefined) {
            const trimmed = Array.isArray(req.body.journal) ? req.body.journal.slice(-30) : [];
            atomicWriteUtf8(path.join(sidecar, 'journal.json'), JSON.stringify(trimmed, null, 2));
        }
        if (req.body?.guardState !== undefined) {
            atomicWriteUtf8(path.join(sidecar, 'guard.json'), JSON.stringify(req.body.guardState, null, 2));
        }
        if (req.body?.hideState !== undefined) {
            atomicWriteUtf8(path.join(sidecar, 'hide.json'), JSON.stringify(req.body.hideState, null, 2));
        }

        return res.json({ ok: true });
    });

    /** CORS-free upstream proxy for Decision / Embedding / Archivist requests. */
    router.post('/proxy', async (req, res) => {
        try {
            const url = String(req.body?.url ?? '').trim();
            if (!/^https?:\/\//i.test(url)) {
                return bad(res, 'Proxy URL must start with http:// or https://');
            }
            const method = String(req.body?.method || 'POST').toUpperCase();
            const headers = { ...(req.body?.headers || {}) };

            // Optional secret injection from SillyTavern's server-side secrets.json
            const secretId = String(req.body?.secretId ?? '').trim();
            const secretKeyId = String(req.body?.secretKeyId ?? '').trim();
            if (!headers['Authorization'] && !headers['x-goog-api-key'] && (secretId || secretKeyId)) {
                const secret = findSecretFromTavern({ secretId, secretKeyId });
                if (secret) {
                    if (req.body?.authMode === 'google') headers['x-goog-api-key'] = secret;
                    else headers['Authorization'] = `Bearer ${secret}`;
                }
            }

            const timeoutMs = Math.min(Math.max(Number(req.body?.timeoutMs) || 60000, 2000), 180000);
            const fetchFn = options.fetchImpl || globalThis.fetch;
            const upstream = await fetchFn(url, {
                method,
                headers,
                body: req.body?.body !== undefined && method !== 'GET' ? JSON.stringify(req.body.body) : undefined,
                signal: AbortSignal.timeout(timeoutMs),
            });

            const rawText = await upstream.text();
            let payload = null;
            try {
                payload = rawText ? JSON.parse(rawText) : null;
            } catch {
                payload = { rawText };
            }

            if (!upstream.ok) {
                const errMsg = payload?.error?.message || payload?.error || rawText.slice(0, 320) || upstream.statusText;
                return res.status(502).json({
                    ok: false,
                    upstreamStatus: upstream.status,
                    error: `Upstream ${upstream.status}: ${errMsg}`,
                    payload,
                });
            }

            return res.json({ ok: true, upstreamStatus: upstream.status, payload });
        } catch (err) {
            return res.status(502).json({
                ok: false,
                error: String(err?.message || err),
            });
        }
    });

    /**
     * Fetch model list from an OpenAI-compatible (`/models`) or Google Native (`/v1beta/models`) endpoint,
     * automatically injecting `apiKey` or SillyTavern's `secrets.json` (`secretId` / `secretKeyId`).
     */
    router.post('/models', async (req, res) => {
        try {
            const baseUrl = String(req.body?.baseUrl ?? '').trim().replace(/\/+$/, '');
            if (!/^https?:\/\//i.test(baseUrl)) {
                return bad(res, 'baseUrl must start with http:// or https://');
            }
            const protocol = String(req.body?.protocol ?? '');
            const isGoogleNative = protocol.startsWith('google_')
                || (/generativelanguage\.googleapis\.com/i.test(baseUrl) && !/\/openai$/i.test(baseUrl));

            let apiKey = String(req.body?.apiKey ?? '').trim();
            const secretId = String(req.body?.secretId ?? '').trim();
            const secretKeyId = String(req.body?.secretKeyId ?? '').trim();
            if (!apiKey && (secretId || secretKeyId)) {
                apiKey = findSecretFromTavern({ secretId, secretKeyId });
            }

            const headers = { Accept: 'application/json' };
            if (apiKey) {
                if (isGoogleNative) headers['x-goog-api-key'] = apiKey;
                else headers['Authorization'] = `Bearer ${apiKey}`;
            }

            let targetUrl = `${baseUrl}/models`;
            if (isGoogleNative) {
                const prefix = /\/v1(?:beta|alpha)?$/i.test(baseUrl) ? baseUrl : `${baseUrl}/v1beta`;
                targetUrl = `${prefix}/models?pageSize=200`;
            }

            const fetchFn = options.fetchImpl || globalThis.fetch;
            const upstream = await fetchFn(targetUrl, {
                method: 'GET',
                headers,
                signal: AbortSignal.timeout(20000),
            });

            const rawText = await upstream.text();
            let payload = null;
            try { payload = rawText ? JSON.parse(rawText) : null; } catch { payload = null; }

            if (!upstream.ok) {
                const errMsg = payload?.error?.message || payload?.error || rawText.slice(0, 280) || upstream.statusText;
                return res.status(502).json({
                    ok: false,
                    error: `Upstream ${upstream.status}: ${errMsg}`,
                });
            }

            const rawList = Array.isArray(payload?.data)
                ? payload.data
                : (Array.isArray(payload?.models) ? payload.models : (Array.isArray(payload) ? payload : []));
            const models = [...new Set(
                rawList
                    .map(item => {
                        if (typeof item === 'string') return item.trim();
                        const rawId = String(item?.id || item?.name || '').trim();
                        return isGoogleNative ? rawId.replace(/^models\//i, '') : rawId;
                    })
                    .filter(Boolean),
            )].sort((a, b) => a.localeCompare(b));

            return res.json({ ok: true, models });
        } catch (err) {
            return res.status(502).json({
                ok: false,
                error: String(err?.message || err),
            });
        }
    });

    console.log('[sillymory] Server plugin ready. Vault root:', rootDir);
}

export async function exit() {
    console.log('[sillymory] Server plugin stopped.');
}
