/**
 * Sillymory — SillyTavern Extension Entry Point.
 *
 * Pre-generation pipeline (`sillymory_generateInterceptor`):
 *   - Runs BEFORE SillyTavern assembles the prompt — zero double-generation!
 *   - Loads active `.md` memories for the configured scope (`chat` / `character` / `both`).
 *   - Matches Unicode hooks + incremental cached embeddings (Top-K) + 1-hop `[[wiki-links]]`.
 *   - Calls Gemini Decision 2 conditionally on ambiguous candidates (single prefill pass, 0 output tokens).
 *   - Injects ONLY winning blocks via `setExtensionPrompt` (no permanent index overhead!).
 *
 * Post-generation pipeline (`MESSAGE_RECEIVED`):
 *   - Every N turns (configurable), runs Decision-2 write/reorganization gate.
 *   - When triggered, invokes the Archivist LLM for `CREATE / UPDATE / SPLIT / MERGE / MOVE / LINK / ARCHIVE / SKIP`,
 *     validates block-ID conservation & MERGE↔SPLIT cycle guards, writes files atomically, and pushes an Undo snapshot.
 */

import { normalizeMarkdownText, parseMarkdownDocument, sanitizeFileName } from './src/markdownBlocks.js';
import { embedTexts, evaluateDecisions } from './src/apiClients.js';
import { buildMemoryCorpus, DEFAULT_RETRIEVAL_CONFIG, retrieveMemoriesForTurn } from './src/retrievalEngine.js';
import {
    applyMemoryOperations,
    DEFAULT_ORGANIZER_CONFIG,
    runMemoryCurator,
    undoMemoryTransaction,
} from './src/memoryOperations.js';
import { HybridMemoryStore } from './src/storageAdapter.js';

const EXTENSION_KEY = 'sillymory';
const PROMPT_KEY = 'sillymory_recalled_memories';
const EXTENSION_FOLDER = new URL('.', import.meta.url).pathname.replace(/\/$/, '').split('/').pop();

export const DEFAULT_SETTINGS = Object.freeze({
    enabled: true,
    scopeMode: 'chat',       // 'chat' | 'both' | 'character'
    writeScope: 'chat',      // 'chat' | 'character'
    injectDepth: 2,
    injectRole: 'system',    // 'system' | 'user'
    useServerProxy: true,
    autoCurate: true,

    decisionSlot: {
        enabled: true,
        protocol: 'openai_decisions', // 'openai_decisions' | 'google_decisions' | 'openai_chat'
        baseUrl: 'http://127.0.0.1:8000/v1',
        model: 'gemini-decision-2',
        apiKey: '',
        autoFallbackProtocol: true,
    },
    embeddingSlot: {
        enabled: true,
        protocol: 'openai_embeddings', // 'openai_embeddings' | 'google_embeddings'
        baseUrl: 'http://127.0.0.1:8000/v1',
        model: 'gemini-embedding-2',
        apiKey: '',
        dimensions: 768,
    },
    archivistSlot: {
        enabled: true,
        protocol: 'openai_chat', // 'openai_chat' | 'google_generate' | 'st_quiet'
        baseUrl: 'http://127.0.0.1:8000/v1',
        model: 'gemini-helium',
        apiKey: '',
        maxTokens: 4096,
        temperature: 0.2,
    },

    retrieval: { ...DEFAULT_RETRIEVAL_CONFIG },
    organizer: { ...DEFAULT_ORGANIZER_CONFIG },

    // Fallback browser vault for character scope when server plugin isn't installed
    browserCharacterVaults: {},
});

let runtimeStore = null;
let curatorBusy = false;
let lastTurnTrace = null;

function getSTContext() {
    return globalThis.SillyTavern?.getContext?.() || null;
}

function getSettings() {
    const ctx = getSTContext();
    if (!ctx) return structuredClone(DEFAULT_SETTINGS);
    const bag = ctx.extensionSettings;
    if (!bag[EXTENSION_KEY]) {
        bag[EXTENSION_KEY] = structuredClone(DEFAULT_SETTINGS);
    }
    const s = bag[EXTENSION_KEY];
    // Deep-fill missing defaults safely on upgrades
    for (const [k, v] of Object.entries(DEFAULT_SETTINGS)) {
        if (s[k] === undefined) {
            s[k] = structuredClone(v);
        } else if (v && typeof v === 'object' && !Array.isArray(v) && k !== 'browserCharacterVaults') {
            s[k] = { ...structuredClone(v), ...s[k] };
        }
    }
    return s;
}

function saveSettings() {
    getSTContext()?.saveSettingsDebounced?.();
}

function resolveScopeIds() {
    const ctx = getSTContext();
    if (!ctx) return { chatId: '', characterId: '' };

    const rawChatId = typeof ctx.getCurrentChatId === 'function'
        ? ctx.getCurrentChatId()
        : (ctx.chatId || ctx.chat_metadata?.chat_id_hash || '');

    let charName = '';
    if (ctx.groupId) {
        charName = `group_${ctx.groupId}`;
    } else if (ctx.characterId !== undefined && ctx.characters?.[ctx.characterId]) {
        const ch = ctx.characters[ctx.characterId];
        charName = ch.avatar || ch.name || String(ctx.characterId);
    }

    return {
        chatId: String(rawChatId || charName || 'default_chat').trim(),
        characterId: String(charName || 'default_character').trim(),
    };
}

function getActiveReadScopes(settings) {
    const { chatId, characterId } = resolveScopeIds();
    const list = [];
    if ((settings.scopeMode === 'chat' || settings.scopeMode === 'both') && chatId) {
        list.push({ scope: 'chat', scopeId: chatId });
    }
    if ((settings.scopeMode === 'character' || settings.scopeMode === 'both') && characterId) {
        list.push({ scope: 'character', scopeId: characterId });
    }
    return list;
}

function getTargetWriteScope(settings) {
    const { chatId, characterId } = resolveScopeIds();
    if (settings.scopeMode === 'character' || settings.writeScope === 'character') {
        return { scope: 'character', scopeId: characterId };
    }
    return { scope: 'chat', scopeId: chatId };
}

function getStore() {
    if (runtimeStore) return runtimeStore;
    runtimeStore = new HybridMemoryStore({
        getRequestHeaders: () => getSTContext()?.getRequestHeaders?.() || { 'Content-Type': 'application/json' },
        getBrowserBag: (scope, scopeId) => {
            const ctx = getSTContext();
            if (scope === 'chat' && ctx?.chatMetadata) {
                if (!ctx.chatMetadata.sillymory_vault) {
                    ctx.chatMetadata.sillymory_vault = { files: {}, vectors: { modelSignature: '', vectors: {} }, journal: [], guard: {} };
                }
                return ctx.chatMetadata.sillymory_vault;
            }
            const s = getSettings();
            if (!s.browserCharacterVaults[scopeId]) {
                s.browserCharacterVaults[scopeId] = { files: {}, vectors: { modelSignature: '', vectors: {} }, journal: [], guard: {} };
            }
            return s.browserCharacterVaults[scopeId];
        },
        saveBrowserBag: scope => {
            const ctx = getSTContext();
            if (scope === 'chat') ctx?.saveMetadataDebounced?.();
            else saveSettings();
        },
    });
    return runtimeStore;
}

async function buildTransport(settings) {
    const store = getStore();
    const hasPlugin = await store.probePlugin();
    return {
        useServerProxy: Boolean(settings.useServerProxy && hasPlugin),
        serverProxy: payload => store.proxyExternalRequest(payload),
        stQuietGenerate: async ({ system, prompt }) => {
            const ctx = getSTContext();
            if (typeof ctx?.generateRaw === 'function') {
                return ctx.generateRaw({ systemPrompt: system, prompt });
            }
            if (typeof ctx?.generateQuietPrompt === 'function') {
                return ctx.generateQuietPrompt(`${system}\n\n${prompt}`, false, false);
            }
            throw new Error('SillyTavern quiet generation API is not available in this context');
        },
    };
}

function extractChatMessages(chatArray) {
    if (!Array.isArray(chatArray)) return [];
    return chatArray
        .filter(m => m && !m.is_system && typeof m.mes === 'string' && m.mes.trim())
        .map(m => ({
            role: m.is_user ? 'user' : 'assistant',
            name: m.name || (m.is_user ? 'User' : 'Character'),
            text: m.mes,
        }));
}

function getKnownCardSummary() {
    const ctx = getSTContext();
    if (!ctx) return '';
    const ch = ctx.characterId !== undefined ? ctx.characters?.[ctx.characterId] : null;
    const parts = [];
    if (ch?.name) parts.push(`Character: ${ch.name}`);
    if (ch?.description) parts.push(`Description: ${String(ch.description).slice(0, 1800)}`);
    if (ch?.personality) parts.push(`Personality: ${String(ch.personality).slice(0, 600)}`);
    return parts.join('\n');
}

function setPromptInjection(promptText, settings) {
    const ctx = getSTContext();
    if (typeof ctx?.setExtensionPrompt !== 'function') return;
    const posInChat = ctx.extension_prompt_types?.IN_CHAT ?? 1;
    const roleMap = ctx.extension_prompt_roles || { SYSTEM: 0, USER: 1, ASSISTANT: 2 };
    const role = settings.injectRole === 'user' ? (roleMap.USER ?? 1) : (roleMap.SYSTEM ?? 0);
    ctx.setExtensionPrompt(
        PROMPT_KEY,
        promptText || '',
        posInChat,
        Number(settings.injectDepth) ?? 2,
        false,
        role,
    );
}

function getChatCooldownState() {
    const ctx = getSTContext();
    const meta = ctx?.chatMetadata;
    if (!meta) return {};
    if (!meta.sillymory_cooldown || typeof meta.sillymory_cooldown !== 'object') {
        meta.sillymory_cooldown = {};
    }
    return meta.sillymory_cooldown;
}

function saveChatCooldownState(map) {
    const ctx = getSTContext();
    if (ctx?.chatMetadata) {
        ctx.chatMetadata.sillymory_cooldown = map;
        ctx.saveMetadataDebounced?.();
    }
}

// ============================================================================
// 1. PRE-GENERATION INTERCEPTOR (registered via manifest.json)
// ============================================================================

export async function runPreGenerationRecall(ephemeralChat, type) {
    const settings = getSettings();
    if (!settings.enabled || type === 'quiet') {
        setPromptInjection('', settings);
        return null;
    }

    const store = getStore();
    const transport = await buildTransport(settings);
    const scopes = getActiveReadScopes(settings);
    if (scopes.length === 0) {
        setPromptInjection('', settings);
        return null;
    }

    // Load all `.md` files across active scopes + primary vector cache
    const rawFiles = [];
    for (const s of scopes) {
        const { filesMap } = await store.loadAllFiles(s.scope, s.scopeId);
        for (const [fileName, content] of Object.entries(filesMap)) {
            rawFiles.push({ scope: s.scope, fileName, content });
        }
    }

    if (rawFiles.length === 0) {
        setPromptInjection('', settings);
        return null;
    }

    const primaryScope = scopes[0];
    const primaryState = await store.loadState(primaryScope.scope, primaryScope.scopeId);
    const messages = extractChatMessages(ephemeralChat || getSTContext()?.chat || []);
    const turnNumber = messages.length + 1;
    const cooldownMap = getChatCooldownState();

    const prevVecCount = Object.keys(primaryState.vectorCache?.vectors || {}).length;
    const result = await retrieveMemoriesForTurn({
        messages,
        rawFiles,
        turnNumber,
        cooldownMap,
        vectorCache: primaryState.vectorCache,
        config: settings.retrieval,
        embeddingSlot: settings.embeddingSlot,
        decisionSlot: settings.decisionSlot,
        transport,
    });

    setPromptInjection(result.promptText, settings);
    saveChatCooldownState(result.cooldownMap);

    // Persist newly computed block embeddings so they are never recalculated!
    const nextVecCount = Object.keys(result.vectorCache?.vectors || {}).length;
    if (result.trace.embeddedNewBlocks > 0 || nextVecCount !== prevVecCount) {
        await store.saveState(primaryScope.scope, primaryScope.scopeId, {
            vectorCache: result.vectorCache,
        });
    }

    lastTurnTrace = result.trace;
    renderTraceBox();
    return result;
}

// Attach to globalThis for SillyTavern's `manifest.json` `generate_interceptor`
globalThis.sillymory_generateInterceptor = async function sillymory_generateInterceptor(chat, _contextSize, _abort, type) {
    try {
        await runPreGenerationRecall(chat, type);
    } catch (err) {
        console.error('[Sillymory] Pre-generation recall failed (continuing generation safely):', err);
    }
};

// ============================================================================
// 2. POST-TURN BACKGROUND CURATOR & MANUAL ACTIONS
// ============================================================================

export async function triggerBackgroundCurator({ forceRun = false } = {}) {
    const settings = getSettings();
    if (!forceRun && (!settings.enabled || !settings.autoCurate)) return null;
    if (curatorBusy) return null;

    const ctx = getSTContext();
    const allMessages = extractChatMessages(ctx?.chat || []);
    if (allMessages.length === 0) return null;

    const step = Math.max(1, Number(settings.organizer.checkEveryMessages) || 4);
    if (!forceRun && allMessages.length % step !== 0) return null;

    curatorBusy = true;
    try {
        const store = getStore();
        const transport = await buildTransport(settings);
        const target = getTargetWriteScope(settings);
        if (!target.scopeId) return null;

        const [{ filesMap }, state] = await Promise.all([
            store.loadAllFiles(target.scope, target.scopeId),
            store.loadState(target.scope, target.scopeId),
        ]);

        const windowSize = Math.max(step + 2, 6);
        const recentMessages = allMessages.slice(-windowSize);

        const res = await runMemoryCurator({
            recentMessages,
            knownCardInfo: getKnownCardSummary(),
            filesMap,
            turnNumber: allMessages.length,
            guardState: state.guardState,
            config: settings.organizer,
            decisionSlot: settings.decisionSlot,
            archivistSlot: settings.archivistSlot,
            transport,
            forceRun,
        });

        if (!res.skipped && (res.changedFiles?.length > 0 || res.deletedFiles?.length > 0)) {
            await store.applyFileChanges(target.scope, target.scopeId, {
                changedFiles: res.changedFiles,
                deletedFiles: res.deletedFiles,
            });

            const nextJournal = [...(state.journal || [])];
            if (res.transaction) {
                nextJournal.push(res.transaction);
                while (nextJournal.length > (settings.organizer.maxUndoEntries || 25)) {
                    nextJournal.shift();
                }
            }
            await store.saveState(target.scope, target.scopeId, {
                journal: nextJournal,
                guardState: res.guardState,
            });

            await refreshVaultUi();
            notifyToast('info', `Sillymory: ${res.transaction?.summary || 'память обновлена'}`);
        } else if (forceRun && res.skipped) {
            notifyToast('info', `Sillymory: новых значимых фактов не найдено (${res.reason})`);
        }
        return res;
    } catch (err) {
        console.error('[Sillymory] Curator error:', err);
        if (forceRun) notifyToast('error', `Sillymory ошибка куратора: ${err?.message || err}`);
        return null;
    } finally {
        curatorBusy = false;
    }
}

export async function handleUndoLastOperation(scopeOverride = '') {
    const settings = getSettings();
    const store = getStore();
    const editorScope = scopeOverride || document.getElementById('sm_editor_scope')?.value || getTargetWriteScope(settings).scope;
    const ids = resolveScopeIds();
    const scopeId = editorScope === 'character' ? ids.characterId : ids.chatId;

    const [{ filesMap }, state] = await Promise.all([
        store.loadAllFiles(editorScope, scopeId),
        store.loadState(editorScope, scopeId),
    ]);

    if (!state.journal || state.journal.length === 0) {
        notifyToast('warning', 'Журнал откатов пуст');
        return false;
    }

    const lastTx = state.journal[state.journal.length - 1];
    const undone = undoMemoryTransaction({ transaction: lastTx, filesMap });

    await store.applyFileChanges(editorScope, scopeId, {
        changedFiles: undone.changedFiles,
        deletedFiles: undone.deletedFiles,
    });
    await store.saveState(editorScope, scopeId, {
        journal: state.journal.slice(0, -1),
    });

    await refreshVaultUi();
    notifyToast('success', `Откачено: ${lastTx.summary || lastTx.txId}`);
    return true;
}

function notifyToast(level, msg) {
    const t = globalThis.toastr;
    if (t && typeof t[level] === 'function') t[level](msg);
    else console.log(`[Sillymory:${level}]`, msg);
}

// ============================================================================
// 3. UI BINDING (Settings Drawer + Obsidian Vault Editor + Wand Menu)
// ============================================================================

async function refreshVaultUi() {
    if (typeof document === 'undefined') return;
    const settings = getSettings();
    const store = getStore();
    const hasPlugin = await store.probePlugin();

    const badge = document.getElementById('sm_storage_badge');
    if (badge) {
        badge.textContent = hasPlugin ? '💾 На диске (Server Plugin)' : '🌐 Browser Storage (без плагина)';
        badge.className = `sm-badge ${hasPlugin ? '' : 'sm-badge-warn'}`;
        if (store.storagePathHint) badge.title = store.storagePathHint;
    }

    const scopeSelect = document.getElementById('sm_editor_scope');
    const activeScope = scopeSelect?.value || 'chat';
    const ids = resolveScopeIds();
    const scopeId = activeScope === 'character' ? ids.characterId : ids.chatId;

    const [{ filesMap }, state] = await Promise.all([
        store.loadAllFiles(activeScope, scopeId),
        store.loadState(activeScope, scopeId),
    ]);

    const rawEntries = Object.entries(filesMap).map(([fileName, content]) => ({ scope: activeScope, fileName, content }));
    const corpus = buildMemoryCorpus(rawEntries);

    const statsBadge = document.getElementById('sm_stats_badge');
    if (statsBadge) {
        statsBadge.textContent = `${Object.keys(filesMap).length} файлов · ${corpus.blocks.length} блоков · Undo: ${state.journal?.length || 0}`;
    }

    const undoBtn = document.getElementById('sm_undo_btn');
    if (undoBtn) {
        undoBtn.disabled = !(state.journal?.length > 0);
        const topTx = state.journal?.[state.journal.length - 1];
        undoBtn.title = topTx ? `Откатить: ${topTx.summary}` : 'Журнал откатов пуст';
    }

    const fileSelect = document.getElementById('sm_file_select');
    const editor = document.getElementById('sm_file_editor');
    if (!fileSelect || !editor) return;

    const prevSelected = fileSelect.value;
    const names = Object.keys(filesMap).sort((a, b) => a.localeCompare(b));
    fileSelect.innerHTML = '';

    if (names.length === 0) {
        const opt = document.createElement('option');
        opt.value = '';
        opt.textContent = '(папка пуста — нажми "+ Новый" или запусти куратора)';
        fileSelect.appendChild(opt);
        editor.value = '';
    } else {
        for (const name of names) {
            const doc = parseMarkdownDocument(filesMap[name], name);
            const opt = document.createElement('option');
            opt.value = name;
            const prefix = doc.meta.archived ? '📦 ' : doc.meta.kind === 'index' ? '🗂️ ' : '📄 ';
            opt.textContent = `${prefix}${name} (${doc.blocks.length} бл.) — ${doc.title}`;
            fileSelect.appendChild(opt);
        }
        const chosen = names.includes(prevSelected) ? prevSelected : names[0];
        fileSelect.value = chosen;
        editor.value = filesMap[chosen] || '';
    }
}

function renderTraceBox() {
    if (typeof document === 'undefined') return;
    const box = document.getElementById('sm_last_trace');
    if (!box || !lastTurnTrace) return;
    const t = lastTurnTrace;
    const lines = [
        `Ход #${t.turnNumber} (${t.latencyMs} мс) · База: ${t.totalBlocks} блоков (новых векторов: ${t.embeddedNewBlocks})`,
        `Хуки: ${t.hookHits.length} · Top-K эмбеддинги: ${t.semanticTopK.length} · [[Ссылки]]: ${t.linkedCandidates.length} · Cooldown пропуск: ${t.cooldownSkipped.length}`,
        `Decision вызван: ${t.decisionCalled ? 'ДА' : 'НЕТ (сработал условный байпас)'} · Впрыснуто в контекст: ${t.injected.length}`,
    ];
    if (t.injected.length) {
        lines.push(`Инъекция: ${t.injected.map(i => `${i.uid} (${i.score}, ${i.reason})`).join(' | ')}`);
    }
    if (t.errors.length) {
        lines.push(`Ошибки: ${t.errors.join('; ')}`);
    }
    box.textContent = lines.join('\n');
}

function bindControls() {
    const s = getSettings();
    const bindCheck = (id, get, set) => {
        const el = document.getElementById(id);
        if (!el) return;
        el.checked = Boolean(get());
        el.addEventListener('change', () => { set(el.checked); saveSettings(); });
    };
    const bindVal = (id, get, set, parser = v => v) => {
        const el = document.getElementById(id);
        if (!el) return;
        el.value = get() ?? '';
        el.addEventListener('change', () => { set(parser(el.value)); saveSettings(); });
    };

    bindCheck('sm_enabled', () => s.enabled, v => { s.enabled = v; });
    bindVal('sm_scope_mode', () => s.scopeMode, v => { s.scopeMode = v; });
    bindVal('sm_write_scope', () => s.writeScope, v => { s.writeScope = v; });
    bindVal('sm_inject_depth', () => s.injectDepth, v => { s.injectDepth = v; }, Number);
    bindVal('sm_inject_role', () => s.injectRole, v => { s.injectRole = v; });
    bindCheck('sm_use_server_proxy', () => s.useServerProxy, v => { s.useServerProxy = v; });

    // Decision slot
    bindCheck('sm_dec_enabled', () => s.decisionSlot.enabled, v => { s.decisionSlot.enabled = v; });
    bindVal('sm_dec_protocol', () => s.decisionSlot.protocol, v => { s.decisionSlot.protocol = v; });
    bindVal('sm_dec_model', () => s.decisionSlot.model, v => { s.decisionSlot.model = v.trim(); });
    bindVal('sm_dec_url', () => s.decisionSlot.baseUrl, v => { s.decisionSlot.baseUrl = v.trim(); });
    bindVal('sm_dec_key', () => s.decisionSlot.apiKey, v => { s.decisionSlot.apiKey = v.trim(); });

    // Embedding slot
    bindCheck('sm_emb_enabled', () => s.embeddingSlot.enabled, v => { s.embeddingSlot.enabled = v; });
    bindVal('sm_emb_protocol', () => s.embeddingSlot.protocol, v => { s.embeddingSlot.protocol = v; });
    bindVal('sm_emb_model', () => s.embeddingSlot.model, v => { s.embeddingSlot.model = v.trim(); });
    bindVal('sm_emb_url', () => s.embeddingSlot.baseUrl, v => { s.embeddingSlot.baseUrl = v.trim(); });
    bindVal('sm_emb_key', () => s.embeddingSlot.apiKey, v => { s.embeddingSlot.apiKey = v.trim(); });
    bindVal('sm_emb_dim', () => s.embeddingSlot.dimensions, v => { s.embeddingSlot.dimensions = v; }, Number);

    // Archivist slot
    bindCheck('sm_auto_curate', () => s.autoCurate, v => { s.autoCurate = v; });
    bindVal('sm_arc_protocol', () => s.archivistSlot.protocol, v => { s.archivistSlot.protocol = v; });
    bindVal('sm_arc_model', () => s.archivistSlot.model, v => { s.archivistSlot.model = v.trim(); });
    bindVal('sm_arc_url', () => s.archivistSlot.baseUrl, v => { s.archivistSlot.baseUrl = v.trim(); });
    bindVal('sm_arc_key', () => s.archivistSlot.apiKey, v => { s.archivistSlot.apiKey = v.trim(); });

    // Retrieval & Organizer tuning
    bindVal('sm_recent_msgs', () => s.retrieval.recentMessagesCount, v => { s.retrieval.recentMessagesCount = v; }, Number);
    bindVal('sm_top_k', () => s.retrieval.topK, v => { s.retrieval.topK = v; }, Number);
    bindVal('sm_max_injected', () => s.retrieval.maxInjectedBlocks, v => { s.retrieval.maxInjectedBlocks = v; }, Number);
    bindVal('sm_dec_threshold', () => s.retrieval.decisionThreshold, v => { s.retrieval.decisionThreshold = v; }, Number);
    bindVal('sm_auto_inject_score', () => s.retrieval.autoInjectSemanticScore, v => { s.retrieval.autoInjectSemanticScore = v; }, Number);
    bindVal('sm_cooldown_turns', () => s.retrieval.cooldownTurns, v => { s.retrieval.cooldownTurns = v; }, Number);
    bindVal('sm_check_every', () => s.organizer.checkEveryMessages, v => { s.organizer.checkEveryMessages = v; }, Number);
    bindVal('sm_min_split_blocks', () => s.organizer.minBlocksForSplit, v => { s.organizer.minBlocksForSplit = v; }, Number);
    bindVal('sm_max_chars', () => s.retrieval.maxInjectedChars, v => { s.retrieval.maxInjectedChars = v; }, Number);
    bindCheck('sm_enable_hooks', () => s.retrieval.enableHooks, v => { s.retrieval.enableHooks = v; });
    bindCheck('sm_follow_links', () => s.retrieval.followWikiLinks, v => { s.retrieval.followWikiLinks = v; });

    // Test buttons
    document.getElementById('sm_dec_test')?.addEventListener('click', async () => {
        try {
            const transport = await buildTransport(s);
            const res = await evaluateDecisions({
                input: 'Alice panicked when invited to jump off the pier into deep lake water.',
                questions: [{ name: 'water_fear', type: 'yesno', instructions: 'Is a childhood drowning trauma relevant to this scene?' }],
                slotConfig: s.decisionSlot,
                transport,
            });
            const p = res.answers.water_fear?.probability;
            notifyToast('success', `Decision OK! P(water_fear) = ${Number(p).toFixed(3)}`);
        } catch (err) {
            notifyToast('error', `Decision ошибка: ${err?.message || err}`);
        }
    });

    document.getElementById('sm_emb_test')?.addEventListener('click', async () => {
        try {
            const transport = await buildTransport(s);
            const [vec] = await embedTexts({
                texts: ['Проверка эмбеддингов Sillymory'],
                slotConfig: s.embeddingSlot,
                transport,
            });
            notifyToast('success', `Embeddings OK! Размерность вектора: ${vec?.length || 0}`);
        } catch (err) {
            notifyToast('error', `Embeddings ошибка: ${err?.message || err}`);
        }
    });

    document.getElementById('sm_curate_now')?.addEventListener('click', () => {
        triggerBackgroundCurator({ forceRun: true });
    });

    // Vault Editor actions
    document.getElementById('sm_editor_scope')?.addEventListener('change', () => refreshVaultUi());
    document.getElementById('sm_file_select')?.addEventListener('change', async e => {
        const scope = document.getElementById('sm_editor_scope')?.value || 'chat';
        const ids = resolveScopeIds();
        const scopeId = scope === 'character' ? ids.characterId : ids.chatId;
        const { filesMap } = await getStore().loadAllFiles(scope, scopeId);
        const editor = document.getElementById('sm_file_editor');
        if (editor) editor.value = filesMap[e.target.value] || '';
    });

    document.getElementById('sm_new_file_btn')?.addEventListener('click', async () => {
        const raw = globalThis.prompt?.('Имя нового .md файла (например, alice.md):', 'notes.md');
        const clean = sanitizeFileName(raw);
        if (!clean) return;
        const scope = document.getElementById('sm_editor_scope')?.value || 'chat';
        const ids = resolveScopeIds();
        const scopeId = scope === 'character' ? ids.characterId : ids.chatId;
        const initial = normalizeMarkdownText(`# ${clean.replace(/\.md$/i, '')}\n\nПервая запись памяти.`, clean);
        await getStore().applyFileChanges(scope, scopeId, {
            changedFiles: [{ fileName: clean, content: initial }],
        });
        await refreshVaultUi();
        const sel = document.getElementById('sm_file_select');
        if (sel) {
            sel.value = clean;
            sel.dispatchEvent(new Event('change'));
        }
    });

    document.getElementById('sm_save_file_btn')?.addEventListener('click', async () => {
        const fileSelect = document.getElementById('sm_file_select');
        const editor = document.getElementById('sm_file_editor');
        const name = sanitizeFileName(fileSelect?.value);
        if (!name || !editor) return;

        const scope = document.getElementById('sm_editor_scope')?.value || 'chat';
        const ids = resolveScopeIds();
        const scopeId = scope === 'character' ? ids.characterId : ids.chatId;
        const store = getStore();
        const [{ filesMap }, state] = await Promise.all([
            store.loadAllFiles(scope, scopeId),
            store.loadState(scope, scopeId),
        ]);

        const normalized = normalizeMarkdownText(editor.value, name);
        const tx = {
            txId: `tx_manual_${Date.now().toString(36)}`,
            timestamp: new Date().toISOString(),
            turnNumber: 0,
            summary: `Ручная правка ${name}`,
            applied: [{ action: 'MANUAL_EDIT', file: name }],
            snapshots: [{
                fileName: name,
                existedBefore: Object.prototype.hasOwnProperty.call(filesMap, name),
                beforeContent: filesMap[name] || '',
                existedAfter: true,
                afterHash: '',
            }],
        };

        await store.applyFileChanges(scope, scopeId, {
            changedFiles: [{ fileName: name, content: normalized }],
        });
        await store.saveState(scope, scopeId, {
            journal: [...(state.journal || []).slice(-24), tx],
        });
        editor.value = normalized;
        await refreshVaultUi();
        notifyToast('success', `Сохранено: ${name}`);
    });

    document.getElementById('sm_delete_file_btn')?.addEventListener('click', async () => {
        const name = sanitizeFileName(document.getElementById('sm_file_select')?.value);
        if (!name) return;
        if (globalThis.confirm && !globalThis.confirm(`Удалить ${name}? (Можно будет вернуть кнопкой Undo)`)) return;

        const scope = document.getElementById('sm_editor_scope')?.value || 'chat';
        const ids = resolveScopeIds();
        const scopeId = scope === 'character' ? ids.characterId : ids.chatId;
        const store = getStore();
        const [{ filesMap }, state] = await Promise.all([
            store.loadAllFiles(scope, scopeId),
            store.loadState(scope, scopeId),
        ]);

        const tx = {
            txId: `tx_del_${Date.now().toString(36)}`,
            timestamp: new Date().toISOString(),
            turnNumber: 0,
            summary: `Удаление ${name}`,
            applied: [{ action: 'DELETE', file: name }],
            snapshots: [{
                fileName: name,
                existedBefore: true,
                beforeContent: filesMap[name] || '',
                existedAfter: false,
                afterHash: '',
            }],
        };

        await store.applyFileChanges(scope, scopeId, { deletedFiles: [name] });
        await store.saveState(scope, scopeId, {
            journal: [...(state.journal || []).slice(-24), tx],
        });
        await refreshVaultUi();
    });

    document.getElementById('sm_undo_btn')?.addEventListener('click', () => handleUndoLastOperation());

    document.getElementById('sm_export_btn')?.addEventListener('click', async () => {
        const scope = document.getElementById('sm_editor_scope')?.value || 'chat';
        const ids = resolveScopeIds();
        const scopeId = scope === 'character' ? ids.characterId : ids.chatId;
        const { filesMap } = await getStore().loadAllFiles(scope, scopeId);
        const blob = new Blob([JSON.stringify({ scope, scopeId, exportedAt: new Date().toISOString(), files: filesMap }, null, 2)], { type: 'application/json' });
        const a = document.createElement('a');
        a.href = URL.createObjectURL(blob);
        a.download = `sillymory_${scope}_${scopeId}.json`;
        a.click();
        URL.revokeObjectURL(a.href);
    });

    const importInput = document.getElementById('sm_import_input');
    document.getElementById('sm_import_btn')?.addEventListener('click', () => importInput?.click());
    importInput?.addEventListener('change', async () => {
        const files = Array.from(importInput.files || []);
        if (!files.length) return;
        const scope = document.getElementById('sm_editor_scope')?.value || 'chat';
        const ids = resolveScopeIds();
        const scopeId = scope === 'character' ? ids.characterId : ids.chatId;
        const batch = [];

        for (const f of files) {
            const text = await f.text();
            if (f.name.toLowerCase().endsWith('.json')) {
                const parsed = JSON.parse(text);
                for (const [k, v] of Object.entries(parsed?.files || {})) {
                    const clean = sanitizeFileName(k);
                    if (clean) batch.push({ fileName: clean, content: normalizeMarkdownText(String(v), clean) });
                }
            } else {
                const clean = sanitizeFileName(f.name);
                if (clean) batch.push({ fileName: clean, content: normalizeMarkdownText(text, clean) });
            }
        }
        if (batch.length) {
            await getStore().applyFileChanges(scope, scopeId, { changedFiles: batch });
            await refreshVaultUi();
            notifyToast('success', `Импортировано файлов: ${batch.length}`);
        }
        importInput.value = '';
    });
}

function attachWandMenuButton() {
    const wandMenu = document.getElementById('extensionsMenu');
    if (!wandMenu || document.getElementById('sm_wand_item')) return;
    const item = document.createElement('div');
    item.id = 'sm_wand_item';
    item.className = 'list-group-item flex-container flexGap5 interactable';
    item.innerHTML = '<div class="fa-solid fa-brain extensionsMenuExtensionButton"></div><span>Sillymory: Обновить память чата</span>';
    item.addEventListener('click', () => triggerBackgroundCurator({ forceRun: true }));
    wandMenu.appendChild(item);
}

// Boot inside SillyTavern browser UI (no-op when imported inside Node unit tests)
if (typeof window !== 'undefined' && typeof document !== 'undefined' && globalThis.jQuery) {
    globalThis.jQuery(async () => {
        try {
            const ctx = getSTContext();
            const settingsUrl = new URL('./settings.html', import.meta.url).href;
            const html = await fetch(settingsUrl).then(r => r.text());
            const container = document.getElementById('extensions_settings2') || document.getElementById('extensions_settings');
            if (container) {
                container.insertAdjacentHTML('beforeend', html);
            }

            bindControls();
            attachWandMenuButton();
            await refreshVaultUi();

            if (ctx?.eventSource && ctx?.event_types) {
                ctx.eventSource.on(ctx.event_types.CHAT_CHANGED, () => {
                    setPromptInjection('', getSettings());
                    refreshVaultUi();
                });
                ctx.eventSource.on(ctx.event_types.MESSAGE_RECEIVED, () => {
                    triggerBackgroundCurator({ forceRun: false });
                });
            }
            console.log(`[Sillymory] Loaded (${EXTENSION_FOLDER})`);
        } catch (err) {
            console.error('[Sillymory] Initialization failed:', err);
        }
    });
}

export { applyMemoryOperations, undoMemoryTransaction };
