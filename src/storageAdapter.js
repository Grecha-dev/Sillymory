/**
 * Sillymory — Hybrid Storage Layer (Server Plugin Disk FS + Browser Fallback).
 *
 * - Primary mode (`disk`): talks to `/api/plugins/sillymory/*` so `.md` files, vector caches,
 *   and undo journals live as real files on disk (`data/default-user/sillymory/characters/<char>/`
 *   and `data/default-user/sillymory/chats/<chat>/`) — directly editable in Obsidian / VS Code!
 * - Zero-plugin fallback (`browser`): if the user installed only the UI extension without
 *   enabling `enableServerPlugins` in `config.yaml`, transparently persists the exact same
 *   `.md` files, vector caches, and undo journals inside `chat_metadata` / `extension_settings`
 *   with 1-click JSON/MD import & export!
 */

import { sanitizeFileName } from './markdownBlocks.js';

const PLUGIN_BASE = '/api/plugins/sillymory';

export class HybridMemoryStore {
    /**
     * @param {{
     *   getRequestHeaders?: () => Record<string, string>,
     *   fetchImpl?: typeof fetch,
     *   getBrowserBag?: (scope: 'chat'|'character', scopeId: string) => object,
     *   saveBrowserBag?: (scope: 'chat'|'character') => void,
     * }} env
     */
    constructor(env = {}) {
        // Native window.fetch needs its global receiver; calling it as a store method throws in browsers.
        this.fetchImpl = env.fetchImpl || (typeof globalThis.fetch === 'function'
            ? globalThis.fetch.bind(globalThis)
            : null);
        this.getRequestHeaders = env.getRequestHeaders || (() => ({ 'Content-Type': 'application/json' }));
        this.getBrowserBag = env.getBrowserBag || (() => this._memFallback);
        this.saveBrowserBag = env.saveBrowserBag || (() => {});
        this._memFallback = {
            files: {},
            vectors: { modelSignature: '', vectors: {} },
            journal: [],
            guard: {},
            hideState: { evacuatedUpTo: -1, batches: [] },
        };
        this.pluginAvailable = null; // null = unknown, true = disk plugin active, false = browser fallback
        this.deltaSupported = null;  // null = unknown, true = /bundle-delta works, false = legacy /bundle only
        this.storagePathHint = '';
        this.pluginProbeError = '';
        // In-memory write-through file & version cache keyed by `${scope}:${scopeId}`
        this._scopeFileCache = new Map();
    }

    async probePlugin(force = false) {
        // A failed probe must not permanently pin the extension to browser storage:
        // the user can enable/restart the ST server plugin while the page stays open.
        if (this.pluginAvailable === true && !force) return true;
        if (typeof this.fetchImpl !== 'function') {
            this.pluginAvailable = false;
            this.pluginProbeError = 'В браузере недоступен fetch';
            return false;
        }
        try {
            const res = await this.fetchImpl(`${PLUGIN_BASE}/ping`, {
                method: 'GET',
                headers: this.getRequestHeaders(),
            });
            if (!res.ok) {
                this.pluginAvailable = false;
                this.pluginProbeError = `HTTP ${res.status}`;
                return false;
            }
            const data = await res.json();
            this.pluginAvailable = Boolean(data?.ok && (data.plugin === undefined || data.plugin === 'sillymory'));
            this.storagePathHint = data?.storageRoot || '';
            this.pluginProbeError = this.pluginAvailable ? '' : 'Ответ плагина не содержит ok: true';
            return this.pluginAvailable;
        } catch (error) {
            this.pluginAvailable = false;
            this.pluginProbeError = error?.message || 'Не удалось обратиться к /ping';
            return false;
        }
    }

    async _pluginPost(route, payload) {
        const res = await this.fetchImpl(`${PLUGIN_BASE}${route}`, {
            method: 'POST',
            headers: {
                ...this.getRequestHeaders(),
                'Content-Type': 'application/json',
            },
            body: JSON.stringify(payload),
        });
        const data = await res.json().catch(() => null);
        if (!res.ok || !data?.ok) {
            throw new Error(data?.error || `Plugin ${route} failed (${res.status})`);
        }
        return data;
    }

    /**
     * Return `{ filesMap, mode: 'disk'|'browser', deltaStats }` for a scope.
     * Uses incremental `/bundle-delta` (`mtimeMs:size` metadata check) when the server plugin is active,
     * transferring 0 file bodies over HTTP when nothing changed on disk (and catching external Obsidian edits!).
     */
    async loadAllFiles(scope, scopeId, { forceFull = false } = {}) {
        if (!scopeId) {
            return { filesMap: {}, mode: 'browser', deltaStats: { unchanged: true, changedCount: 0, deletedCount: 0 } };
        }
        const cacheKey = `${scope}:${scopeId}`;

        if (await this.probePlugin()) {
            const cached = !forceFull ? this._scopeFileCache.get(cacheKey) : null;

            if (cached && this.deltaSupported !== false) {
                try {
                    const delta = await this._pluginPost('/bundle-delta', {
                        scope,
                        scopeId,
                        knownVersions: cached.versions,
                    });
                    this.deltaSupported = true;
                    const changedNames = Object.keys(delta.changed || {});
                    const deletedNames = Array.isArray(delta.deleted) ? delta.deleted : [];

                    if (!delta.unchanged) {
                        for (const [fn, body] of Object.entries(delta.changed || {})) {
                            cached.files[fn] = body;
                        }
                        for (const del of deletedNames) {
                            delete cached.files[del];
                        }
                        cached.versions = delta.versions || {};
                    }

                    return {
                        filesMap: { ...cached.files },
                        mode: 'disk',
                        deltaStats: {
                            unchanged: Boolean(delta.unchanged),
                            changedCount: changedNames.length,
                            deletedCount: deletedNames.length,
                        },
                    };
                } catch {
                    // Graceful fallback if talking to an older v1.0/v1.1 server plugin without `/bundle-delta`
                    this.deltaSupported = false;
                }
            }

            const data = await this._pluginPost('/bundle', { scope, scopeId });
            const files = data.files || {};
            const versions = data.versions || {};
            this._scopeFileCache.set(cacheKey, {
                files: { ...files },
                versions: { ...versions },
            });
            return {
                filesMap: { ...files },
                mode: 'disk',
                deltaStats: {
                    unchanged: false,
                    changedCount: Object.keys(files).length,
                    deletedCount: 0,
                },
            };
        }

        const bag = this._ensureBag(scope, scopeId);
        return {
            filesMap: { ...bag.files },
            mode: 'browser',
            deltaStats: { unchanged: true, changedCount: 0, deletedCount: 0 },
        };
    }

    /** Write / update multiple `.md` files and delete removed ones atomically (with write-through cache update). */
    async applyFileChanges(scope, scopeId, { changedFiles = [], deletedFiles = [] }) {
        if (!scopeId) return;
        const cacheKey = `${scope}:${scopeId}`;
        const normalizedChanged = changedFiles
            .map(f => ({ fileName: sanitizeFileName(f.fileName), content: String(f.content ?? '') }))
            .filter(f => f.fileName);
        const normalizedDeleted = deletedFiles.map(sanitizeFileName).filter(Boolean);

        if (await this.probePlugin()) {
            const resp = await this._pluginPost('/batch-write', {
                scope,
                scopeId,
                changedFiles: normalizedChanged,
                deletedFiles: normalizedDeleted,
            });
            const cached = this._scopeFileCache.get(cacheKey);
            if (cached) {
                for (const f of normalizedChanged) {
                    cached.files[f.fileName] = f.content;
                    if (resp?.versions?.[f.fileName]) {
                        cached.versions[f.fileName] = resp.versions[f.fileName];
                    } else {
                        delete cached.versions[f.fileName]; // force refresh on next delta if version missing
                    }
                }
                for (const del of normalizedDeleted) {
                    delete cached.files[del];
                    delete cached.versions[del];
                }
            }
            return;
        }
        const bag = this._ensureBag(scope, scopeId);
        for (const f of normalizedChanged) {
            bag.files[f.fileName] = f.content;
        }
        for (const del of normalizedDeleted) {
            delete bag.files[del];
        }
        this.saveBrowserBag(scope);
    }

    async loadState(scope, scopeId) {
        if (!scopeId) {
            return {
                vectorCache: { modelSignature: '', vectors: {} },
                journal: [],
                guardState: { lockMap: {}, recentLineages: [] },
                hideState: { evacuatedUpTo: -1, batches: [] },
            };
        }
        if (await this.probePlugin()) {
            const data = await this._pluginPost('/state-read', { scope, scopeId });
            return {
                vectorCache: data.vectorCache || { modelSignature: '', vectors: {} },
                journal: Array.isArray(data.journal) ? data.journal : [],
                guardState: data.guardState || { lockMap: {}, recentLineages: [] },
                hideState: data.hideState || { evacuatedUpTo: -1, batches: [] },
            };
        }
        const bag = this._ensureBag(scope, scopeId);
        return {
            vectorCache: bag.vectors || { modelSignature: '', vectors: {} },
            journal: Array.isArray(bag.journal) ? bag.journal : [],
            guardState: bag.guard || { lockMap: {}, recentLineages: [] },
            hideState: bag.hideState || { evacuatedUpTo: -1, batches: [] },
        };
    }

    async saveState(scope, scopeId, { vectorCache, journal, guardState, hideState }) {
        if (!scopeId) return;
        if (await this.probePlugin()) {
            await this._pluginPost('/state-write', {
                scope,
                scopeId,
                ...(vectorCache !== undefined ? { vectorCache } : {}),
                ...(journal !== undefined ? { journal } : {}),
                ...(guardState !== undefined ? { guardState } : {}),
                ...(hideState !== undefined ? { hideState } : {}),
            });
            return;
        }
        const bag = this._ensureBag(scope, scopeId);
        if (vectorCache !== undefined) bag.vectors = vectorCache;
        if (journal !== undefined) bag.journal = journal;
        if (guardState !== undefined) bag.guard = guardState;
        if (hideState !== undefined) bag.hideState = hideState;
        this.saveBrowserBag(scope);
    }

    /** Proxy an external HTTP API call through the server plugin (solves CORS + supports ST secrets.json). */
    async proxyExternalRequest(reqPayload) {
        const res = await this.fetchImpl(`${PLUGIN_BASE}/proxy`, {
            method: 'POST',
            headers: {
                ...this.getRequestHeaders(),
                'Content-Type': 'application/json',
            },
            body: JSON.stringify(reqPayload),
        });
        const data = await res.json().catch(() => null);
        if (!res.ok || !data?.ok) {
            const err = new Error(data?.error || `Proxy HTTP ${data?.upstreamStatus || res.status}`);
            err.status = data?.upstreamStatus || res.status;
            err.payload = data?.payload;
            throw err;
        }
        return data.payload;
    }

    /** Fetch model list from an endpoint via the server plugin (injects ST `secrets.json` if needed). */
    async fetchExternalModels(reqPayload) {
        const res = await this.fetchImpl(`${PLUGIN_BASE}/models`, {
            method: 'POST',
            headers: {
                ...this.getRequestHeaders(),
                'Content-Type': 'application/json',
            },
            body: JSON.stringify(reqPayload),
        });
        const data = await res.json().catch(() => null);
        if (!res.ok || !data?.ok) {
            throw new Error(data?.error || `Models HTTP ${res.status}`);
        }
        return Array.isArray(data.models) ? data.models : [];
    }

    _ensureBag(scope, scopeId) {
        const bag = this.getBrowserBag(scope, scopeId);
        if (!bag.files || typeof bag.files !== 'object') bag.files = {};
        if (!bag.vectors || typeof bag.vectors !== 'object') bag.vectors = { modelSignature: '', vectors: {} };
        if (!Array.isArray(bag.journal)) bag.journal = [];
        if (!bag.guard || typeof bag.guard !== 'object') bag.guard = { lockMap: {}, recentLineages: [] };
        if (!bag.hideState || typeof bag.hideState !== 'object') bag.hideState = { evacuatedUpTo: -1, batches: [] };
        return bag;
    }
}
