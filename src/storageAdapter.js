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
        this.fetchImpl = env.fetchImpl || globalThis.fetch;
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
        this.storagePathHint = '';
    }

    async probePlugin(force = false) {
        if (this.pluginAvailable !== null && !force) return this.pluginAvailable;
        if (typeof this.fetchImpl !== 'function') {
            this.pluginAvailable = false;
            return false;
        }
        try {
            const res = await this.fetchImpl(`${PLUGIN_BASE}/ping`, {
                method: 'GET',
                headers: this.getRequestHeaders(),
            });
            if (!res.ok) {
                this.pluginAvailable = false;
                return false;
            }
            const data = await res.json();
            this.pluginAvailable = Boolean(data?.ok);
            this.storagePathHint = data?.storageRoot || '';
            return this.pluginAvailable;
        } catch {
            this.pluginAvailable = false;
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

    /** Return `{ filesMap: Record<fileName, content>, mode: 'disk'|'browser' }` for a scope. */
    async loadAllFiles(scope, scopeId) {
        if (!scopeId) return { filesMap: {}, mode: 'browser' };
        if (await this.probePlugin()) {
            const data = await this._pluginPost('/bundle', { scope, scopeId });
            return { filesMap: data.files || {}, mode: 'disk' };
        }
        const bag = this._ensureBag(scope, scopeId);
        return { filesMap: { ...bag.files }, mode: 'browser' };
    }

    /** Write / update multiple `.md` files and delete removed ones atomically. */
    async applyFileChanges(scope, scopeId, { changedFiles = [], deletedFiles = [] }) {
        if (!scopeId) return;
        if (await this.probePlugin()) {
            await this._pluginPost('/batch-write', {
                scope,
                scopeId,
                changedFiles: changedFiles
                    .map(f => ({ fileName: sanitizeFileName(f.fileName), content: String(f.content ?? '') }))
                    .filter(f => f.fileName),
                deletedFiles: deletedFiles.map(sanitizeFileName).filter(Boolean),
            });
            return;
        }
        const bag = this._ensureBag(scope, scopeId);
        for (const f of changedFiles) {
            const clean = sanitizeFileName(f.fileName);
            if (clean) bag.files[clean] = String(f.content ?? '');
        }
        for (const del of deletedFiles) {
            const clean = sanitizeFileName(del);
            if (clean) delete bag.files[clean];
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
