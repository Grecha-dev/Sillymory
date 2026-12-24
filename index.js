/**
 * Sillymory — SillyTavern Extension Entry Point (v1.1).
 *
 * Pre-generation pipeline (`sillymory_generateInterceptor`):
 *   - Runs BEFORE SillyTavern assembles the prompt — zero double-generation!
 *   - Loads active `.md` memories for the configured scope (`chat` / `character` / `both`).
 *   - Matches Unicode/Cyrillic inflection hooks + incremental cached embeddings (Top-K) + 1-hop `[[wiki-links]]`.
 *   - Calls Gemini Decision 2 conditionally on ambiguous candidates (single prefill pass, 0 output tokens).
 *   - Injects ONLY winning blocks + optional `_story_state.md` continuity anchor when older messages were hidden.
 *
 * Post-generation pipeline (`MESSAGE_RECEIVED`):
 *   - Runs 5-Detector Decision-2 Importance Radar (`plot`, `character_reveal`, `state_shift`, `scene_ended`, `already_known`).
 *   - When triggered, invokes the Archivist LLM for `CREATE / UPDATE / SPLIT / MERGE / MOVE / LINK / ARCHIVE / SKIP`
 *     with strict block-ID conservation, MERGE↔SPLIT cycle guards, and Undo snapshots.
 *   - Monitors live context budget; when active tokens exceed threshold X, runs Safety Harvest on any uncurated
 *     older messages + refreshes `_story_state.md`, then hides the old prefix via SillyTavern's native `/hide`
 *     (`hideChatMessageRange` / `is_system`) with 1-click Unhide rollback!
 */

import {
    normalizeMarkdownText,
    parseMarkdownDocument,
    sanitizeFileName,
    toWikiStem,
} from './src/markdownBlocks.js';
import { embedTexts, evaluateDecisions, fetchAvailableModels } from './src/apiClients.js';
import {
    buildMemoryCorpus,
    DEFAULT_RETRIEVAL_CONFIG,
    IncrementalCorpusIndex,
    retrieveMemoriesForTurn,
} from './src/retrievalEngine.js';
import {
    applyMemoryOperations,
    DEFAULT_ORGANIZER_CONFIG,
    runMemoryCurator,
    undoMemoryTransaction,
} from './src/memoryOperations.js';
import {
    DEFAULT_AUTO_HIDE_CONFIG,
    estimateTextTokens,
    executeAutoHide,
    measureChatContext,
    rollbackAutoHide,
} from './src/contextAutoHide.js';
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
    floatingButton: {
        enabled: true,
        left: null, // null = default bottom-right docking
        top: null,
    },

    decisionSlot: {
        enabled: true,
        profileId: '',
        protocol: 'openai_decisions', // 'openai_decisions' | 'google_decisions' | 'openai_chat'
        baseUrl: 'http://127.0.0.1:8000/v1',
        model: 'gemini-decision-2',
        apiKey: '',
        secretId: '',
        secretKeyId: '',
        cachedModels: [],
        autoFallbackProtocol: true,
    },
    embeddingSlot: {
        enabled: true,
        profileId: '',
        protocol: 'openai_embeddings', // 'openai_embeddings' | 'google_embeddings'
        baseUrl: 'http://127.0.0.1:8000/v1',
        model: 'gemini-embedding-2',
        apiKey: '',
        secretId: '',
        secretKeyId: '',
        cachedModels: [],
        dimensions: 768,
    },
    archivistSlot: {
        enabled: true,
        profileId: '',
        protocol: 'openai_chat', // 'openai_chat' | 'google_generate' | 'st_quiet'
        baseUrl: 'http://127.0.0.1:8000/v1',
        model: 'gemini-helium',
        apiKey: '',
        secretId: '',
        secretKeyId: '',
        cachedModels: [],
        maxTokens: 4096,
        temperature: 0.2,
    },

    retrieval: { ...DEFAULT_RETRIEVAL_CONFIG },
    organizer: { ...DEFAULT_ORGANIZER_CONFIG },
    autoHide: { ...DEFAULT_AUTO_HIDE_CONFIG },

    // Fallback browser vault for character scope when server plugin isn't installed
    browserCharacterVaults: {},
});

let runtimeStore = null;
let runtimeCorpusIndex = new IncrementalCorpusIndex();
let runtimeCorpusScopeSig = '';
let curatorBusy = false;
let lastTurnTrace = null;
let lastInjectedBlocks = [];
let lastRadarReport = null;
let cachedNativeHideFn = undefined;

function getSTContext() {
    return globalThis.SillyTavern?.getContext?.() || null;
}

function getSettings() {
    const ctx = getSTContext();
    if (!ctx?.extensionSettings) return structuredClone(DEFAULT_SETTINGS);
    const bag = ctx.extensionSettings;
    if (!bag[EXTENSION_KEY] || typeof bag[EXTENSION_KEY] !== 'object' || Array.isArray(bag[EXTENSION_KEY])) {
        bag[EXTENSION_KEY] = structuredClone(DEFAULT_SETTINGS);
        return bag[EXTENSION_KEY];
    }
    const s = bag[EXTENSION_KEY];
    // Fill defaults without detaching slots already in use by the UI.
    for (const [k, defaultValue] of Object.entries(DEFAULT_SETTINGS)) {
        if (s[k] === undefined || s[k] === null) {
            s[k] = structuredClone(defaultValue);
            continue;
        }
        if (defaultValue && typeof defaultValue === 'object' && !Array.isArray(defaultValue) && k !== 'browserCharacterVaults') {
            const target = s[k];
            if (!target || typeof target !== 'object' || Array.isArray(target)) {
                s[k] = structuredClone(defaultValue);
                continue;
            }
            for (const [childKey, childDefault] of Object.entries(defaultValue)) {
                if (target[childKey] === undefined || target[childKey] === null) {
                    target[childKey] = structuredClone(childDefault);
                }
            }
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
                    ctx.chatMetadata.sillymory_vault = {
                        files: {},
                        vectors: { modelSignature: '', vectors: {} },
                        journal: [],
                        guard: {},
                        hideState: { evacuatedUpTo: -1, batches: [] },
                    };
                }
                return ctx.chatMetadata.sillymory_vault;
            }
            const s = getSettings();
            if (!s.browserCharacterVaults[scopeId]) {
                s.browserCharacterVaults[scopeId] = {
                    files: {},
                    vectors: { modelSignature: '', vectors: {} },
                    journal: [],
                    guard: {},
                    hideState: { evacuatedUpTo: -1, batches: [] },
                };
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
        fetchModels: payload => store.fetchExternalModels(payload),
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

/**
 * Resolve SillyTavern's native `hideChatMessageRange(start, end, unhide)` function dynamically
 * (works across ST third-party folders `/scripts/extensions/third-party/Sillymory/` and built-in `/scripts/extensions/Sillymory/`),
 * with a clean DOM + `chat[i].is_system` + `saveChatConditional` fallback.
 */
async function resolveNativeHideRangeFn() {
    if (cachedNativeHideFn !== undefined) return cachedNativeHideFn;
    const ctx = getSTContext();
    if (typeof ctx?.hideChatMessageRange === 'function') {
        cachedNativeHideFn = ctx.hideChatMessageRange;
        return cachedNativeHideFn;
    }
    if (typeof window !== 'undefined') {
        for (const relPath of ['../../../chats.js', '../../chats.js', '/scripts/chats.js']) {
            try {
                const mod = await import(relPath);
                if (typeof mod?.hideChatMessageRange === 'function') {
                    cachedNativeHideFn = mod.hideChatMessageRange;
                    return cachedNativeHideFn;
                }
            } catch {
                /* try next relative location */
            }
        }
    }
    cachedNativeHideFn = null;
    return null;
}

async function applyTavernHideRange(start, end, unhide) {
    const nativeFn = await resolveNativeHideRangeFn();
    const ctx = getSTContext();
    if (nativeFn) {
        await nativeFn(start, end, unhide);
    } else if (Array.isArray(ctx?.chat)) {
        const hide = !unhide;
        for (let i = start; i <= end; i++) {
            if (!ctx.chat[i]) continue;
            ctx.chat[i].is_system = hide;
            if (typeof document !== 'undefined') {
                const block = document.querySelector(`.mes[mesid="${i}"]`);
                if (block) block.setAttribute('is_system', String(hide));
            }
        }
    }
    await ctx?.saveChatConditional?.();
}

/**
 * Accurately resolve the active API's full context window size in SillyTavern.
 *
 * IMPORTANT: In ST's `script.js`, `export let max_context = 2048` is ONLY updated for Text Completion
 * backends (`kobold`, `textgenerationwebui`, `novel`). When `mainApi === 'openai'` (Chat Completion:
 * Gemini, Claude, OpenAI, OpenRouter, Custom Proxy), `ctx.maxContext` stays stuck at `2048` while the
 * user's real slider value lives in `ctx.chatCompletionSettings.openai_max_context`!
 */
export function getActiveMaxContextTokens(settings, overrideSize = 0) {
    const ctx = getSTContext();
    const mainApi = String(ctx?.mainApi || '').toLowerCase();
    const oaiMax = Number(ctx?.chatCompletionSettings?.openai_max_context) || 0;
    const textGenMax = Number(
        ctx?.textCompletionSettings?.max_context
        || ctx?.powerUserSettings?.context_size
        || ctx?.maxContext
        || 0,
    );

    let detected = 0;
    if (mainApi === 'openai') {
        detected = oaiMax > 512 ? oaiMax : 0;
    } else if (mainApi) {
        detected = textGenMax > 512 ? textGenMax : (oaiMax > 512 ? oaiMax : 0);
    } else {
        // Fallback when `mainApi` isn't exposed (e.g. unit test mocks): prefer the larger configured slider
        // over ST's hardcoded 2048 initial default
        if (oaiMax > 512 && (textGenMax <= 2048 || oaiMax >= textGenMax)) {
            detected = oaiMax;
        } else if (textGenMax > 512) {
            detected = textGenMax;
        }
    }

    // Note: `overrideSize` passed to `generate_interceptor` is `getMaxPromptTokens()` (max_context minus max_response).
    // Always take `Math.max(detected, overrideSize)` so the gauge reflects the full context ceiling!
    const best = Math.max(detected, Number(overrideSize) > 512 ? Number(overrideSize) : 0);
    if (best > 512) return best;
    return Number(settings?.autoHide?.fallbackMaxContextTokens) || 81920;
}

function getStaticCardOverheadTokens() {
    const cardText = getKnownCardSummary();
    return estimateTextTokens(cardText) + 450; // Card + base system prompt margin
}

function extractChatMessages(chatArray) {
    if (!Array.isArray(chatArray)) return [];
    const out = [];
    for (let i = 0; i < chatArray.length; i++) {
        const m = chatArray[i];
        if (!m || m.is_system || typeof m.mes !== 'string' || !m.mes.trim()) continue;
        out.push({
            index: i,
            role: m.is_user ? 'user' : 'assistant',
            name: m.name || (m.is_user ? 'User' : 'Character'),
            text: m.mes,
        });
    }
    return out;
}

function getKnownCardSummary() {
    const ctx = getSTContext();
    if (!ctx) return '';
    const ch = ctx.characterId !== undefined ? ctx.characters?.[ctx.characterId] : null;
    const parts = [];
    if (ch?.name) parts.push(`Character: ${ch.name}`);
    if (ch?.description) parts.push(`Description: ${String(ch.description).slice(0, 1800)}`);
    if (ch?.personality) parts.push(`Personality: ${String(ch.personality).slice(0, 600)}`);
    if (ch?.scenario) parts.push(`Scenario: ${String(ch.scenario).slice(0, 500)}`);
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

export async function runPreGenerationRecall(ephemeralChat, type, contextSize = 0) {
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

    const scopeSig = scopes.map(s => `${s.scope}:${s.scopeId}`).join('|');
    if (scopeSig !== runtimeCorpusScopeSig) {
        runtimeCorpusIndex.clear();
        runtimeCorpusScopeSig = scopeSig;
    }

    const rawFiles = [];
    let deltaChangedTotal = 0;
    let deltaDeletedTotal = 0;
    for (const s of scopes) {
        const { filesMap, deltaStats } = await store.loadAllFiles(s.scope, s.scopeId);
        deltaChangedTotal += deltaStats?.changedCount || 0;
        deltaDeletedTotal += deltaStats?.deletedCount || 0;
        for (const [fileName, content] of Object.entries(filesMap)) {
            rawFiles.push({ scope: s.scope, fileName, content });
        }
    }

    if (rawFiles.length === 0) {
        runtimeCorpusIndex.clear();
        setPromptInjection('', settings);
        refreshContextMeterUi(contextSize);
        return null;
    }

    const fullChat = ephemeralChat || getSTContext()?.chat || [];
    const hasHiddenHistory = Array.isArray(fullChat) && fullChat.some(m => Boolean(m?.is_system));
    const primaryScope = scopes[0];
    const primaryState = await store.loadState(primaryScope.scope, primaryScope.scopeId);
    const messages = extractChatMessages(fullChat);
    const turnNumber = messages.length + 1;
    const cooldownMap = getChatCooldownState();

    const prevVecCount = Object.keys(primaryState.vectorCache?.vectors || {}).length;
    const result = await retrieveMemoriesForTurn({
        messages,
        rawFiles,
        corpusIndex: runtimeCorpusIndex,
        turnNumber,
        hasHiddenHistory,
        cooldownMap,
        vectorCache: primaryState.vectorCache,
        config: settings.retrieval,
        embeddingSlot: settings.embeddingSlot,
        decisionSlot: settings.decisionSlot,
        transport,
    });
    result.trace.diskDelta = { changed: deltaChangedTotal, deleted: deltaDeletedTotal };

    setPromptInjection(result.promptText, settings);
    saveChatCooldownState(result.cooldownMap);

    const nextVecCount = Object.keys(result.vectorCache?.vectors || {}).length;
    if (result.trace.embeddedNewBlocks > 0 || nextVecCount !== prevVecCount) {
        await store.saveState(primaryScope.scope, primaryScope.scopeId, {
            vectorCache: result.vectorCache,
        });
    }

    lastTurnTrace = result.trace;
    lastInjectedBlocks = result.injectedBlocks || [];
    renderTraceBox();
    refreshContextMeterUi(contextSize);
    return result;
}

globalThis.sillymory_generateInterceptor = async function sillymory_generateInterceptor(chat, contextSize, _abort, type) {
    try {
        await runPreGenerationRecall(chat, type, contextSize);
    } catch (err) {
        console.error('[Sillymory] Pre-generation recall failed (continuing generation safely):', err);
    }
};

// ============================================================================
// 2. POST-TURN CURATOR + 5-DETECTOR RADAR + ZERO-LOSS AUTO-HIDE
// ============================================================================

async function persistCuratorResult(store, target, prevState, res, maxUndoEntries = 25) {
    if (res.skipped || (!res.changedFiles?.length && !res.deletedFiles?.length)) {
        return prevState.journal || [];
    }
    await store.applyFileChanges(target.scope, target.scopeId, {
        changedFiles: res.changedFiles,
        deletedFiles: res.deletedFiles,
    });

    const nextJournal = [...(prevState.journal || [])];
    if (res.transaction) {
        nextJournal.push(res.transaction);
        while (nextJournal.length > maxUndoEntries) {
            nextJournal.shift();
        }
    }
    await store.saveState(target.scope, target.scopeId, {
        journal: nextJournal,
        guardState: res.guardState,
    });
    return nextJournal;
}

export async function triggerBackgroundCurator({ forceRun = false } = {}) {
    const settings = getSettings();
    if (!forceRun && (!settings.enabled || !settings.autoCurate)) return null;
    if (curatorBusy) return null;

    const ctx = getSTContext();
    const rawChat = ctx?.chat || [];
    const visibleMessages = extractChatMessages(rawChat);
    if (visibleMessages.length === 0) return null;

    const step = Math.max(1, Number(settings.organizer.checkEveryMessages) || 4);
    const shouldCheckRadar = forceRun || (visibleMessages.length % step === 0);

    curatorBusy = true;
    try {
        const store = getStore();
        const transport = await buildTransport(settings);
        const target = getTargetWriteScope(settings);
        const ids = resolveScopeIds();
        if (!target.scopeId) return null;

        let res = null;
        let sceneBoundaryDetected = false;

        if (shouldCheckRadar) {
            const [{ filesMap }, state] = await Promise.all([
                store.loadAllFiles(target.scope, target.scopeId),
                store.loadState(target.scope, target.scopeId),
            ]);

            const windowSize = Math.max(step + 2, 6);
            const recentMessages = visibleMessages.slice(-windowSize);
            const maxVisibleIndex = recentMessages[recentMessages.length - 1]?.index ?? -1;

            res = await runMemoryCurator({
                recentMessages,
                knownCardInfo: getKnownCardSummary(),
                activeInjectedMemories: lastInjectedBlocks,
                filesMap,
                turnNumber: visibleMessages.length,
                guardState: state.guardState,
                config: settings.organizer,
                decisionSlot: settings.decisionSlot,
                archivistSlot: settings.archivistSlot,
                transport,
                forceRun,
            });

            if (res?.gateReport) {
                lastRadarReport = res.gateReport;
                renderRadarPills();
            }
            sceneBoundaryDetected = Boolean(res?.sceneBoundaryDetected);

            if (!res.skipped && (res.changedFiles?.length > 0 || res.deletedFiles?.length > 0)) {
                await persistCuratorResult(store, target, state, res, settings.organizer.maxUndoEntries || 25);

                // Advance evacuation watermark for chat hide tracker since these messages were just curated!
                if (ids.chatId && maxVisibleIndex >= 0) {
                    const chatState = await store.loadState('chat', ids.chatId);
                    const prevEvac = chatState.hideState?.evacuatedUpTo ?? -1;
                    if (maxVisibleIndex > prevEvac) {
                        await store.saveState('chat', ids.chatId, {
                            hideState: {
                                ...(chatState.hideState || { batches: [] }),
                                evacuatedUpTo: maxVisibleIndex,
                            },
                        });
                    }
                }

                notifyToast('info', `Sillymory: ${res.transaction?.summary || 'память обновлена'}`);
            } else if (forceRun && res.skipped) {
                notifyToast('info', `Sillymory: новых значимых фактов не найдено (${res.reason})`);
            }
        }

        // Check Zero-Loss Auto-Hide after curator pass (on every turn when enabled)
        if (settings.enabled && settings.autoHide?.enabled && ids.chatId) {
            await runContextAutoHideInternal({
                force: false,
                sceneBoundaryDetected,
                settings,
                store,
                transport,
            });
        }

        await refreshVaultUi();
        return res;
    } catch (err) {
        console.error('[Sillymory] Curator error:', err);
        if (forceRun) notifyToast('error', `Sillymory ошибка куратора: ${err?.message || err}`);
        return null;
    } finally {
        curatorBusy = false;
    }
}

async function runContextAutoHideInternal({
    force = false,
    sceneBoundaryDetected = false,
    settings = getSettings(),
    store = getStore(),
    transport = null,
} = {}) {
    const ctx = getSTContext();
    const rawChat = ctx?.chat || [];
    const ids = resolveScopeIds();
    const target = getTargetWriteScope(settings);
    if (!ids.chatId || !Array.isArray(rawChat) || rawChat.length === 0) return null;

    const activeTransport = transport || await buildTransport(settings);
    const chatState = await store.loadState('chat', ids.chatId);

    const hideRes = await executeAutoHide({
        chat: rawChat,
        hideState: chatState.hideState,
        maxContextTokens: getActiveMaxContextTokens(settings),
        staticOverheadTokens: getStaticCardOverheadTokens(),
        sceneBoundaryDetected,
        force,
        config: settings.autoHide,
        hideRangeFn: applyTavernHideRange,
        harvestChunkFn: async ({ messages, updateSceneAnchor }) => {
            // Safety Harvest: load latest vault state & force-extract all durable facts + _story_state.md before hiding!
            const [{ filesMap }, targetState] = await Promise.all([
                store.loadAllFiles(target.scope, target.scopeId),
                store.loadState(target.scope, target.scopeId),
            ]);
            const harvestRes = await runMemoryCurator({
                recentMessages: messages,
                knownCardInfo: getKnownCardSummary(),
                activeInjectedMemories: lastInjectedBlocks,
                filesMap,
                turnNumber: rawChat.length,
                guardState: targetState.guardState,
                config: settings.organizer,
                decisionSlot: settings.decisionSlot,
                archivistSlot: settings.archivistSlot,
                transport: activeTransport,
                forceRun: true,
                updateSceneAnchor,
            });
            await persistCuratorResult(store, target, targetState, harvestRes, settings.organizer.maxUndoEntries || 25);
        },
    });

    if (hideRes.executed) {
        await store.saveState('chat', ids.chatId, { hideState: hideRes.hideState });
        refreshContextMeterUi();
        notifyToast(
            'success',
            `Sillymory Auto-Hide: скрыто ${hideRes.batch.hiddenCount} старых сообщ. (-${hideRes.batch.freedTokens} ток., эвакуаций в .md: ${hideRes.harvestPasses})`,
        );
    } else if (force) {
        notifyToast('info', `Авто-скрытие не требуется (${hideRes.reason})`);
    }
    return hideRes;
}

export async function triggerManualAutoHide() {
    if (curatorBusy) return null;
    curatorBusy = true;
    try {
        const res = await runContextAutoHideInternal({ force: true });
        await refreshVaultUi();
        return res;
    } catch (err) {
        notifyToast('error', `Ошибка эвакуации/хайда: ${err?.message || err}`);
        return null;
    } finally {
        curatorBusy = false;
    }
}

export async function triggerUnhideRollback(mode = 'last', batchId = '') {
    const ctx = getSTContext();
    const ids = resolveScopeIds();
    if (!ids.chatId || !Array.isArray(ctx?.chat)) return null;

    const store = getStore();
    const chatState = await store.loadState('chat', ids.chatId);
    const res = await rollbackAutoHide({
        chat: ctx.chat,
        hideState: chatState.hideState,
        mode,
        batchId,
        hideRangeFn: applyTavernHideRange,
    });

    if (res.restored) {
        await store.saveState('chat', ids.chatId, { hideState: res.hideState });
        await refreshVaultUi();
        notifyToast('success', `Раскрыто сообщений (/unhide): ${res.restoredCount}`);
    } else {
        notifyToast('warning', mode === 'all' ? 'В чате нет скрытых сообщений' : 'Нет записанных пачек авто-хайда для отката');
    }
    return res;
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
// 3. UI: CONTEXT GAUGE, SEGMENTED TABS, RADAR PILLS & OBSIDIAN STUDIO MODAL
// ============================================================================

function formatInt(n) {
    return Number(n || 0).toLocaleString('ru-RU');
}

function refreshContextMeterUi(overrideMax = 0) {
    if (typeof document === 'undefined') return;
    const settings = getSettings();
    const chat = getSTContext()?.chat || [];
    const metrics = measureChatContext(chat, {
        maxContextTokens: getActiveMaxContextTokens(settings, overrideMax),
        staticOverheadTokens: getStaticCardOverheadTokens(),
        config: settings.autoHide,
    });

    const summaryEl = document.getElementById('sm_ctx_summary');
    const hiddenEl = document.getElementById('sm_ctx_hidden_pill');
    const fillEl = document.getElementById('sm_ctx_fill');
    const markerEl = document.getElementById('sm_ctx_marker');

    if (summaryEl) {
        summaryEl.innerHTML = `<i class="fa-solid fa-gauge-high"></i> Контекст: <b>${formatInt(metrics.totalActiveTokens)}</b> / ${formatInt(metrics.maxContextTokens)} ток. (${metrics.fillPercentOfMax}%) · Порог: ${formatInt(metrics.effectiveThreshold)}`;
    }
    if (hiddenEl) {
        hiddenEl.textContent = `Скрыто (/hide): ${metrics.hiddenCount} сообщ. (${formatInt(metrics.hiddenChatTokens)} ток.)`;
    }
    if (fillEl) {
        const pct = Math.min(100, Math.max(0, (metrics.totalActiveTokens / metrics.maxContextTokens) * 100));
        fillEl.style.width = `${pct.toFixed(1)}%`;
        const isDanger = metrics.totalActiveTokens >= metrics.effectiveThreshold;
        const isWarn = !isDanger && metrics.totalActiveTokens >= metrics.effectiveThreshold * 0.85;
        fillEl.classList.toggle('is-danger', isDanger);
        fillEl.classList.toggle('is-warn', isWarn);
    }
    if (markerEl) {
        const markPct = Math.min(99, Math.max(5, (metrics.effectiveThreshold / metrics.maxContextTokens) * 100));
        markerEl.style.left = `${markPct.toFixed(1)}%`;
    }
    syncFloatingLauncherUi(metrics);
}

function renderRadarPills() {
    if (typeof document === 'undefined') return;
    const wrap = document.getElementById('sm_radar_pills');
    if (!wrap || !lastRadarReport?.detectors) return;

    const thresh = getSettings().organizer.writeGateThreshold || 0.6;
    const dupThresh = getSettings().organizer.duplicateGateThreshold || 0.78;
    const d = lastRadarReport.detectors;
    const labels = [
        ['plotEvent', 'Сюжет', d.plotEvent, d.plotEvent >= thresh, false],
        ['charReveal', 'Персонаж/Лор', d.charReveal, d.charReveal >= thresh, false],
        ['stateShift', 'Сдвиг/Предметы', d.stateShift, d.stateShift >= thresh, false],
        ['sceneEnded', 'Конец сцены', d.sceneEnded, d.sceneEnded >= thresh, false],
        ['alreadyKnown', 'Анти-дубль', d.alreadyKnown, false, d.alreadyKnown >= dupThresh],
    ];

    for (const [key, title, val, isLit, isDup] of labels) {
        const chip = wrap.querySelector(`[data-det="${key}"]`);
        if (!chip) continue;
        chip.textContent = `${title}: ${(Number(val || 0) * 100).toFixed(0)}%`;
        chip.classList.toggle('is-lit', Boolean(isLit));
        chip.classList.toggle('is-dup', Boolean(isDup));
    }
}

async function refreshVaultUi() {
    if (typeof document === 'undefined') return;
    refreshContextMeterUi();

    const store = getStore();
    const hasPlugin = await store.probePlugin();

    const badge = document.getElementById('sm_storage_badge');
    if (badge) {
        badge.textContent = hasPlugin ? '💾 На диске (Obsidian)' : '🌐 Браузер (Web Storage)';
        badge.className = `sm-badge ${hasPlugin ? '' : 'sm-badge-warn'}`;
        badge.title = hasPlugin
            ? (store.storagePathHint || 'Серверный плагин Sillymory активен')
            : `Плагин не отвечает: ${store.pluginProbeError || 'неизвестная ошибка'}. Проверь /api/plugins/sillymory/ping, путь plugins/sillymory/index.mjs и перезапусти SillyTavern.`;
        badge.onclick = async () => {
            if (hasPlugin) return;
            const active = await store.probePlugin(true);
            notifyToast(active ? 'success' : 'warning', active
                ? 'Серверный плагин Sillymory подключён'
                : 'Серверный плагин не найден: проверь config.yaml и перезапусти SillyTavern');
            await refreshVaultUi();
        };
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
            const prefix = doc.meta.archived
                ? '📦 '
                : doc.meta.kind === 'anchor'
                    ? '🧭 '
                    : doc.meta.kind === 'index'
                        ? '🗂️ '
                        : '📄 ';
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
    const cc = t.corpusCache;
    const corpusInfo = cc
        ? (cc.unchangedHit
            ? `Кэш корпуса: O(1) HIT (${cc.totalFiles} файлов, 0 перепарсено)`
            : `Кэш корпуса: перепарсено ${cc.reparsedFiles}/${cc.totalFiles} (переиспользовано: ${cc.reusedFiles})`)
        : '';
    const lines = [
        `Ход #${t.turnNumber} (${t.latencyMs} мс) · Активных блоков: ${t.totalBlocks} (новых векторов: ${t.embeddedNewBlocks}) · Якорь сцены: ${t.anchorActive ? 'ВКЛ' : '—'}`,
        ...(corpusInfo ? [corpusInfo] : []),
        `Хуки: ${t.hookHits.length} · Top-K эмбеддинги: ${t.semanticTopK.length} · [[Ссылки]]: ${t.linkedCandidates.length} · Cooldown пропуск: ${t.cooldownSkipped.length}`,
        `Decision вызван: ${t.decisionCalled ? 'ДА' : 'НЕТ (условный байпас)'} · Впрыснуто в сцену: ${t.injected.length}`,
    ];
    if (t.injected.length) {
        lines.push(`Инъекция: ${t.injected.map(i => `${i.uid} (${i.score}, ${i.reason})`).join(' | ')}`);
    }
    if (t.errors.length) {
        lines.push(`Ошибки: ${t.errors.join('; ')}`);
    }
    box.textContent = lines.join('\n');
}

function escapeHtml(str) {
    return String(str ?? '')
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;');
}

function renderBlockTextWithWikiLinks(rawText) {
    const escaped = escapeHtml(rawText);
    return escaped.replace(/\[\[([^\]|#]+)(?:[|#][^\]]*)?\]\]/g, (_m, target) => {
        const stem = target.trim();
        return `<a href="#" class="sm-inline-wikilink" data-wikilink="${escapeHtml(stem)}">[[${escapeHtml(stem)}]]</a>`;
    });
}

// ============================================================================
// FULLSCREEN OBSIDIAN MEMORY STUDIO MODAL
// ============================================================================

export async function openMemoryStudioModal(initialScope = '') {
    if (typeof document === 'undefined') return;
    document.getElementById('sm_studio_modal')?.remove();

    const settings = getSettings();
    const liveMetrics = measureChatContext(getSTContext()?.chat || [], {
        maxContextTokens: getActiveMaxContextTokens(settings),
        staticOverheadTokens: getStaticCardOverheadTokens(),
        config: settings.autoHide,
    });

    const backdrop = document.createElement('div');
    backdrop.id = 'sm_studio_modal';
    backdrop.className = 'sm-studio-backdrop';
    backdrop.innerHTML = `
        <div class="sm-studio-window" role="dialog" aria-label="Sillymory Memory Studio">
            <div class="sm-studio-topbar">
                <div class="sm-studio-title">
                    <span class="sm-brand-orb"><i class="fa-solid fa-diagram-project"></i></span>
                    <span>Sillymory · Студия памяти</span>
                    <select id="sm_st_scope" class="text_pole sm-select-compact">
                        <option value="chat">Папка чата</option>
                        <option value="character">Папка персонажа</option>
                    </select>
                    <span id="sm_st_ctx_pill" class="sm-studio-ctx-pill" title="Текущая заполненность активного контекста">
                        <i class="fa-solid fa-gauge-high"></i>
                        ${formatInt(liveMetrics.totalActiveTokens)} / ${formatInt(liveMetrics.maxContextTokens)} (${liveMetrics.fillPercentOfMax}%)
                    </span>
                </div>
                <div class="sm-studio-toolbar">
                    <button id="sm_st_curate_btn" class="menu_button sm-btn-sm" type="button" title="Принудительно запустить куратора памяти по последним сообщениям">
                        <i class="fa-solid fa-wand-magic-sparkles"></i><span class="sm-btn-label">Куратор</span>
                    </button>
                    <button id="sm_st_mode_btn" class="menu_button sm-btn-sm sm-btn-accent" type="button">
                        <i class="fa-solid fa-code"></i><span class="sm-btn-label">Режим: Карточки</span>
                    </button>
                    <button id="sm_st_new_btn" class="menu_button sm-btn-sm" type="button">
                        <i class="fa-solid fa-plus"></i><span class="sm-btn-label">Новый .md</span>
                    </button>
                    <button id="sm_st_undo_btn" class="menu_button sm-btn-sm" type="button">
                        <i class="fa-solid fa-rotate-left"></i><span class="sm-btn-label">Undo</span>
                    </button>
                    <button id="sm_st_panel_btn" class="menu_button sm-btn-sm" type="button" title="Показать/скрыть правую панель связей и истории">
                        <i class="fa-solid fa-table-columns"></i><span class="sm-btn-label">Связи</span>
                    </button>
                    <button id="sm_st_settings_btn" class="menu_button sm-btn-sm" type="button" title="Перейти к настройкам Sillymory в панели расширений">
                        <i class="fa-solid fa-gear"></i>
                    </button>
                    <button id="sm_st_close_btn" class="menu_button sm-btn-sm" type="button">
                        <i class="fa-solid fa-xmark"></i><span class="sm-btn-label">Закрыть</span>
                    </button>
                </div>
            </div>

            <div class="sm-studio-mob-tabs" role="tablist" aria-label="Разделы Студии памяти">
                <button class="sm-mob-tab" data-mob-pane="files" type="button">
                    <i class="fa-solid fa-folder-tree"></i> Файлы <span id="sm_mob_files_cnt" class="sm-mob-cnt">0</span>
                </button>
                <button class="sm-mob-tab active" data-mob-pane="doc" type="button">
                    <i class="fa-solid fa-book-open"></i> Заметка
                </button>
                <button class="sm-mob-tab" data-mob-pane="links" type="button">
                    <i class="fa-solid fa-diagram-project"></i> Связи &amp; История
                </button>
            </div>

            <div id="sm_st_body" class="sm-studio-body" data-mob-active="doc">
                <div class="sm-studio-left">
                    <div class="sm-studio-search-box">
                        <input id="sm_st_search" type="text" class="text_pole" placeholder="Поиск по файлам, хукам и тексту…" />
                    </div>
                    <div id="sm_st_filelist" class="sm-studio-filelist"></div>
                </div>

                <div class="sm-studio-center">
                    <div id="sm_st_doc_header" class="sm-doc-header"></div>
                    <div id="sm_st_canvas" class="sm-doc-canvas"></div>
                </div>

                <div class="sm-studio-right">
                    <div class="sm-side-section">
                        <div class="sm-side-section-title"><i class="fa-solid fa-arrow-turn-up"></i> Обратные ссылки (Backlinks)</div>
                        <div id="sm_st_backlinks" class="sm-side-list"></div>
                    </div>
                    <div class="sm-side-section">
                        <div class="sm-side-section-title"><i class="fa-solid fa-clock-rotate-left"></i> Журнал транзакций (Undo)</div>
                        <div id="sm_st_journal" class="sm-side-list"></div>
                    </div>
                    <div class="sm-side-section">
                        <div class="sm-side-section-title"><i class="fa-solid fa-eye-slash"></i> Пачки авто-хайда (/hide)</div>
                        <div id="sm_st_hides" class="sm-side-list"></div>
                    </div>
                </div>
            </div>
        </div>
    `;
    document.body.appendChild(backdrop);
    // Keep the mobile sheet full-screen even when ST/theme CSS is cached or overrides extension CSS.
    const studioWindow = backdrop.querySelector('.sm-studio-window');
    const phoneLayout = window.matchMedia?.('(max-width: 768px), (pointer: coarse) and (max-width: 1100px)').matches
        || window.innerWidth <= 768;
    if (phoneLayout) {
        Object.assign(backdrop.style, {
            position: 'fixed', inset: '0', width: '100vw', height: '100dvh',
            display: 'flex', overflow: 'hidden', zIndex: '2147483000', padding: '0',
        });
        Object.assign(studioWindow?.style || {}, {
            width: '100vw', height: '100dvh', minHeight: '0', maxHeight: 'none',
            flex: '1 1 auto', borderRadius: '0', border: '0',
        });
    }

    const scopeSel = backdrop.querySelector('#sm_st_scope');
    scopeSel.value = initialScope || document.getElementById('sm_editor_scope')?.value || 'chat';

    let editMode = false; // false = visual cards, true = raw markdown
    let activeFile = '';
    let filterQuery = '';
    let mobilePane = 'doc'; // 'files' | 'doc' | 'links'
    let cachedFiles = {};
    let cachedDocs = {};
    let cachedState = {};
    let chatHideState = { batches: [] };

    const setMobilePane = pane => {
        mobilePane = pane;
        const bodyEl = backdrop.querySelector('#sm_st_body');
        if (bodyEl) bodyEl.setAttribute('data-mob-active', pane);
        backdrop.querySelectorAll('.sm-mob-tab[data-mob-pane]').forEach(btn => {
            btn.classList.toggle('active', btn.getAttribute('data-mob-pane') === pane);
        });
    };
    backdrop.querySelectorAll('.sm-mob-tab[data-mob-pane]').forEach(btn => {
        btn.addEventListener('click', () => setMobilePane(btn.getAttribute('data-mob-pane') || 'doc'));
    });

    const loadStudioData = async () => {
        const scope = scopeSel.value;
        const ids = resolveScopeIds();
        const scopeId = scope === 'character' ? ids.characterId : ids.chatId;
        const store = getStore();
        const [{ filesMap }, state, cState] = await Promise.all([
            store.loadAllFiles(scope, scopeId),
            store.loadState(scope, scopeId),
            ids.chatId ? store.loadState('chat', ids.chatId) : Promise.resolve({ hideState: { batches: [] } }),
        ]);
        cachedFiles = filesMap;
        cachedState = state;
        chatHideState = cState.hideState || { batches: [] };
        cachedDocs = {};
        for (const [fn, raw] of Object.entries(filesMap)) {
            cachedDocs[fn] = parseMarkdownDocument(raw, fn);
        }
        const names = Object.keys(cachedFiles).sort((a, b) => a.localeCompare(b));
        if (!activeFile || !cachedFiles[activeFile]) {
            activeFile = names[0] || '';
        }
        if (!activeFile && mobilePane === 'doc') {
            setMobilePane('files');
        }
        renderStudio();
    };

    const jumpToWikiTarget = stemRaw => {
        const targetLower = toWikiStem(stemRaw).toLowerCase();
        const match = Object.keys(cachedFiles).find(fn => toWikiStem(fn).toLowerCase() === targetLower);
        if (match) {
            activeFile = match;
            editMode = false;
            setMobilePane('doc');
            renderStudio();
        } else {
            notifyToast('warning', `Заметка [[${stemRaw}]] пока не создана`);
        }
    };

    const renderStudio = () => {
        const fileListEl = backdrop.querySelector('#sm_st_filelist');
        const headerEl = backdrop.querySelector('#sm_st_doc_header');
        const canvasEl = backdrop.querySelector('#sm_st_canvas');
        const backlinksEl = backdrop.querySelector('#sm_st_backlinks');
        const journalEl = backdrop.querySelector('#sm_st_journal');
        const hidesEl = backdrop.querySelector('#sm_st_hides');
        const modeBtn = backdrop.querySelector('#sm_st_mode_btn');
        const undoBtn = backdrop.querySelector('#sm_st_undo_btn');

        modeBtn.innerHTML = editMode
            ? '<i class="fa-solid fa-grip"></i> Markdown'
            : '<i class="fa-solid fa-code"></i> Карточки';
        modeBtn.title = editMode ? 'Переключить обратно на визуальные карточки блоков' : 'Переключить на редактирование сырого Markdown-кода';
        undoBtn.disabled = !(cachedState.journal?.length > 0);
        const mobCnt = backdrop.querySelector('#sm_mob_files_cnt');
        if (mobCnt) mobCnt.textContent = String(Object.keys(cachedFiles).length);

        const q = filterQuery.trim().toLowerCase();
        const names = Object.keys(cachedFiles)
            .sort((a, b) => a.localeCompare(b))
            .filter(fn => {
                if (!q) return true;
                const d = cachedDocs[fn];
                return fn.toLowerCase().includes(q)
                    || d.title.toLowerCase().includes(q)
                    || d.meta.hooks.some(h => h.toLowerCase().includes(q))
                    || cachedFiles[fn].toLowerCase().includes(q);
            });

        fileListEl.innerHTML = names.length
            ? names.map(fn => {
                const d = cachedDocs[fn];
                const icon = d.meta.archived
                    ? '📦'
                    : d.meta.kind === 'anchor'
                        ? '🧭'
                        : d.meta.kind === 'index'
                            ? '🗂️'
                            : '📄';
                return `
                    <div class="sm-file-item ${fn === activeFile ? 'active' : ''}" data-fn="${escapeHtml(fn)}">
                        <div class="sm-file-item-main">
                            <span class="sm-file-item-title">${icon} ${escapeHtml(d.title || fn)}</span>
                            <span class="sm-file-item-sub">${escapeHtml(fn)}</span>
                        </div>
                        <span class="sm-file-count">${d.blocks.length}</span>
                    </div>
                `;
            }).join('')
            : '<div class="sm-empty-state">Файлов нет</div>';

        fileListEl.querySelectorAll('.sm-file-item').forEach(el => {
            el.addEventListener('click', () => {
                activeFile = el.getAttribute('data-fn') || '';
                setMobilePane('doc');
                renderStudio();
            });
        });

        // Center stage
        if (!activeFile || !cachedDocs[activeFile]) {
            headerEl.innerHTML = '<div class="sm-doc-heading"><h3>Нет выбранной заметки</h3></div>';
            canvasEl.innerHTML = '<div class="sm-empty-state">Создай заметку кнопкой «+ Новый .md» или запусти куратора памяти на текущем чате.</div>';
            backlinksEl.innerHTML = '<div class="sm-empty-state">—</div>';
        } else {
            const doc = cachedDocs[activeFile];
            const hookChips = doc.meta.hooks.map(h => `<span class="sm-chip-hook"><i class="fa-solid fa-magnet"></i> ${escapeHtml(h)}</span>`).join('');
            const linkChips = doc.meta.links.map(l => `<span class="sm-chip-link" data-wikilink="${escapeHtml(l)}"><i class="fa-solid fa-link"></i> [[${escapeHtml(l)}]]</span>`).join('');

            headerEl.innerHTML = `
                <div class="sm-doc-heading">
                    <h3>${escapeHtml(doc.title)} <small style="opacity:0.55;font-weight:400">(${escapeHtml(doc.fileName)} · ${escapeHtml(doc.meta.kind)})</small></h3>
                    <div class="sm-doc-meta-chips">${hookChips}${linkChips || '<span style="font-size:0.76em;opacity:0.55">Без внешних ссылок</span>'}</div>
                </div>
                <div class="sm-inline-btns">
                    ${editMode ? '<button id="sm_st_save_raw" class="menu_button sm-btn-sm sm-btn-accent" type="button"><i class="fa-solid fa-floppy-disk"></i> Сохранить .md</button>' : ''}
                    <button id="sm_st_archive_toggle" class="menu_button sm-btn-sm" type="button">
                        <i class="fa-solid fa-box-archive"></i> ${doc.meta.archived ? 'Разархивировать' : 'В архив'}
                    </button>
                </div>
            `;

            if (editMode) {
                canvasEl.innerHTML = `<textarea id="sm_st_raw_ta" class="text_pole sm-studio-raw-editor">${escapeHtml(cachedFiles[activeFile])}</textarea>`;
                headerEl.querySelector('#sm_st_save_raw')?.addEventListener('click', async () => {
                    const ta = canvasEl.querySelector('#sm_st_raw_ta');
                    if (!ta) return;
                    const scope = scopeSel.value;
                    const ids = resolveScopeIds();
                    const scopeId = scope === 'character' ? ids.characterId : ids.chatId;
                    const normalized = normalizeMarkdownText(ta.value, activeFile);
                    await getStore().applyFileChanges(scope, scopeId, {
                        changedFiles: [{ fileName: activeFile, content: normalized }],
                    });
                    editMode = false;
                    await loadStudioData();
                    await refreshVaultUi();
                    notifyToast('success', `Сохранено: ${activeFile}`);
                });
            } else if (doc.blocks.length === 0) {
                canvasEl.innerHTML = `<div class="sm-empty-state">${doc.meta.kind === 'index' ? 'Это навигационный файл-индекс после SPLIT. Кликни по [[ссылкам]] выше для перехода к дочерним заметкам.' : 'В файле пока нет блоков.'}</div>`;
            } else {
                canvasEl.innerHTML = doc.blocks.map((b, idx) => {
                    const bHooks = (b.hooks || []).map(h => `<span class="sm-chip-hook">${escapeHtml(h)}</span>`).join(' ');
                    return `
                        <div class="sm-block-card">
                            <div class="sm-block-card-head">
                                <span>Блок #${idx + 1} · <span class="sm-block-id">${escapeHtml(b.id)}</span></span>
                                <span>${bHooks}</span>
                            </div>
                            <div class="sm-block-body">${renderBlockTextWithWikiLinks(b.text)}</div>
                        </div>
                    `;
                }).join('');
            }

            // Bind archive button & clickable [[wiki-links]]
            headerEl.querySelector('#sm_st_archive_toggle')?.addEventListener('click', async () => {
                const scope = scopeSel.value;
                const ids = resolveScopeIds();
                const scopeId = scope === 'character' ? ids.characterId : ids.chatId;
                const res = applyMemoryOperations({
                    operations: [{ action: 'ARCHIVE', file: activeFile, archived: !doc.meta.archived }],
                    filesMap: cachedFiles,
                });
                if (res.changedFiles.length) {
                    await getStore().applyFileChanges(scope, scopeId, { changedFiles: res.changedFiles });
                    await loadStudioData();
                    await refreshVaultUi();
                }
            });

            backdrop.querySelectorAll('[data-wikilink]').forEach(el => {
                el.addEventListener('click', ev => {
                    ev.preventDefault();
                    jumpToWikiTarget(el.getAttribute('data-wikilink') || '');
                });
            });

            // Compute Backlinks pointing to `activeFile`
            const myStem = toWikiStem(activeFile).toLowerCase();
            const inbound = Object.values(cachedDocs).filter(
                other => other.fileName !== activeFile && other.meta.links.some(l => l.toLowerCase() === myStem),
            );
            backlinksEl.innerHTML = inbound.length
                ? inbound.map(d => `<div class="sm-chip-link" data-backlink="${escapeHtml(d.fileName)}">← ${escapeHtml(d.title)} (${escapeHtml(d.fileName)})</div>`).join('')
                : '<div class="sm-tx-item" style="opacity:0.6">Нет входящих ссылок</div>';
            backlinksEl.querySelectorAll('[data-backlink]').forEach(el => {
                el.addEventListener('click', () => {
                    activeFile = el.getAttribute('data-backlink') || '';
                    setMobilePane('doc');
                    renderStudio();
                });
            });
        }

        // Right column: Undo Journal
        const txs = [...(cachedState.journal || [])].reverse().slice(0, 8);
        journalEl.innerHTML = txs.length
            ? txs.map(tx => `<div class="sm-tx-item"><b>${escapeHtml(tx.summary || tx.txId)}</b><span>Ход #${tx.turnNumber || 0}</span></div>`).join('')
            : '<div class="sm-tx-item" style="opacity:0.6">Транзакций пока нет</div>';

        // Right column: Auto-Hide Batches with per-batch Unhide button
        const batches = (chatHideState.batches || []).slice(0, 6);
        hidesEl.innerHTML = batches.length
            ? batches.map(b => {
                const rangeStr = (b.ranges || []).map(r => `#${r.start}..#${r.end}`).join(', ');
                return `
                    <div class="sm-tx-item">
                        <b>Скрыто ${b.hiddenCount} сообщ. (${escapeHtml(rangeStr)})</b>
                        <div style="display:flex;justify-content:space-between;align-items:center;margin-top:4px;">
                            <span>-${formatInt(b.freedTokens)} ток.</span>
                            <button class="menu_button sm-btn-sm" data-unhide-id="${escapeHtml(b.id)}" type="button">Вернуть</button>
                        </div>
                    </div>
                `;
            }).join('')
            : '<div class="sm-tx-item" style="opacity:0.6">Авто-хайд ещё не срабатывал</div>';

        hidesEl.querySelectorAll('[data-unhide-id]').forEach(btn => {
            btn.addEventListener('click', async () => {
                await triggerUnhideRollback('batch', btn.getAttribute('data-unhide-id') || '');
                await loadStudioData();
            });
        });
    };

    // Modal toolbar events
    const onEsc = ev => {
        if (ev.key === 'Escape') closeStudio();
    };
    const closeStudio = () => {
        window.removeEventListener('keydown', onEsc);
        backdrop.remove();
    };
    window.addEventListener('keydown', onEsc);

    backdrop.addEventListener('click', ev => {
        if (ev.target === backdrop) closeStudio();
    });
    backdrop.querySelector('#sm_st_close_btn')?.addEventListener('click', closeStudio);
    backdrop.querySelector('#sm_st_curate_btn')?.addEventListener('click', async () => {
        await triggerBackgroundCurator({ forceRun: true });
        await loadStudioData();
    });
    backdrop.querySelector('#sm_st_panel_btn')?.addEventListener('click', () => {
        const bodyEl = backdrop.querySelector('#sm_st_body');
        if (!bodyEl) return;
        if (window.innerWidth <= 768) {
            setMobilePane(mobilePane === 'links' ? 'doc' : 'links');
        } else if (window.innerWidth <= 1100) {
            bodyEl.classList.toggle('force-right-panel');
        } else {
            bodyEl.classList.toggle('hide-right-panel');
        }
    });
    backdrop.querySelector('#sm_st_settings_btn')?.addEventListener('click', () => {
        closeStudio();
        openSettingsDrawerInTavern();
    });
    scopeSel.addEventListener('change', () => { activeFile = ''; loadStudioData(); });
    backdrop.querySelector('#sm_st_search')?.addEventListener('input', ev => {
        filterQuery = ev.target.value || '';
        renderStudio();
    });
    backdrop.querySelector('#sm_st_mode_btn')?.addEventListener('click', () => {
        editMode = !editMode;
        renderStudio();
    });
    backdrop.querySelector('#sm_st_undo_btn')?.addEventListener('click', async () => {
        await handleUndoLastOperation(scopeSel.value);
        await loadStudioData();
    });
    backdrop.querySelector('#sm_st_new_btn')?.addEventListener('click', async () => {
        const raw = globalThis.prompt?.('Имя нового .md файла:', 'new_topic.md');
        const clean = sanitizeFileName(raw);
        if (!clean) return;
        const scope = scopeSel.value;
        const ids = resolveScopeIds();
        const scopeId = scope === 'character' ? ids.characterId : ids.chatId;
        const initial = normalizeMarkdownText(`# ${clean.replace(/\.md$/i, '')}\n\nНовая запись памяти.`, clean);
        await getStore().applyFileChanges(scope, scopeId, {
            changedFiles: [{ fileName: clean, content: initial }],
        });
        activeFile = clean;
        editMode = true;
        setMobilePane('doc');
        await loadStudioData();
        await refreshVaultUi();
    });

    await loadStudioData();
}

// ============================================================================
// 4. SETTINGS DRAWER BINDING, ST CONNECTION PROFILES / MODELS & WAND MENU
// ============================================================================

const KNOWN_API_DEFAULT_URLS = Object.freeze({
    openai: 'https://api.openai.com/v1',
    openrouter: 'https://openrouter.ai/api/v1',
    makersuite: 'https://generativelanguage.googleapis.com/v1beta/openai',
    google: 'https://generativelanguage.googleapis.com/v1beta/openai',
    groq: 'https://api.groq.com/openai/v1',
    deepseek: 'https://api.deepseek.com/v1',
    mistralai: 'https://api.mistral.ai/v1',
    mistral: 'https://api.mistral.ai/v1',
    xai: 'https://api.x.ai/v1',
    togetherai: 'https://api.together.xyz/v1',
    fireworks: 'https://api.fireworks.ai/inference/v1',
    perplexity: 'https://api.perplexity.ai',
    moonshot: 'https://api.moonshot.ai/v1',
    siliconflow: 'https://api.siliconflow.cn/v1',
    nanogpt: 'https://nano-gpt.com/api/v1',
    chutes: 'https://llm.chutes.ai/v1',
    electronhub: 'https://api.electronhub.ai/v1',
    aimlapi: 'https://api.aimlapi.com/v1',
    featherless: 'https://api.featherless.ai/v1',
});

const KNOWN_API_SECRET_SLOTS = Object.freeze({
    custom: 'api_key_custom',
    openai: 'api_key_openai',
    openrouter: 'api_key_openrouter',
    makersuite: 'api_key_makersuite',
    google: 'api_key_makersuite',
    claude: 'api_key_claude',
    anthropic: 'api_key_claude',
    groq: 'api_key_groq',
    deepseek: 'api_key_deepseek',
    mistralai: 'api_key_mistralai',
    mistral: 'api_key_mistralai',
    xai: 'api_key_xai',
    togetherai: 'api_key_togetherai',
    fireworks: 'api_key_fireworks',
    perplexity: 'api_key_perplexity',
    cohere: 'api_key_cohere',
    moonshot: 'api_key_moonshot',
    siliconflow: 'api_key_siliconflow',
    nanogpt: 'api_key_nanogpt',
    chutes: 'api_key_chutes',
    electronhub: 'api_key_electronhub',
    aimlapi: 'api_key_aimlapi',
    featherless: 'api_key_featherless',
    vllm: 'api_key_vllm',
    ooba: 'api_key_ooba',
    koboldcpp: 'api_key_koboldcpp',
    llamacpp: 'api_key_llamacpp',
    tabby: 'api_key_tabby',
    aphrodite: 'api_key_aphrodite',
});

/**
 * Extract normalized connection details (`baseUrl`, `model`, `secretId`, `secretKeyId`, `api`)
 * from any SillyTavern Connection Manager profile (including ST v1.13+ `custom-connection` snapshots)
 * or from SillyTavern's currently active connection (`__current__`).
 */
export function resolveTavernProfileConnection(profileOrSpecial, ctx = getSTContext()) {
    if (!profileOrSpecial) return null;

    if (profileOrSpecial === '__current__') {
        const oai = ctx?.chatCompletionSettings || {};
        const tgw = ctx?.textCompletionSettings || {};
        const mainApi = String(ctx?.mainApi || '').toLowerCase();
        if (mainApi === 'openai' || !mainApi) {
            const src = String(oai.chat_completion_source || 'custom').toLowerCase();
            const baseUrl = String(
                (src === 'custom' ? oai.custom_url : '')
                || oai.reverse_proxy
                || KNOWN_API_DEFAULT_URLS[src]
                || oai.custom_url
                || '',
            ).trim();
            const modelKey = `${src}_model`;
            const model = String(oai.custom_model || oai[modelKey] || oai.openai_model || '').trim();
            return {
                id: '__current__',
                name: 'Текущее подключение ST',
                api: src,
                baseUrl,
                model,
                secretId: '',
                secretKeyId: KNOWN_API_SECRET_SLOTS[src] || '',
            };
        }
        const tcType = String(tgw.type || mainApi).toLowerCase();
        const serverUrl = String(tgw.server_urls?.[tcType] || tgw.api_server || '').trim();
        return {
            id: '__current__',
            name: 'Текущее подключение ST',
            api: tcType,
            baseUrl: serverUrl,
            model: String(tgw[`${tcType}_model`] || tgw.model || '').trim(),
            secretId: '',
            secretKeyId: KNOWN_API_SECRET_SLOTS[tcType] || '',
        };
    }

    const p = typeof profileOrSpecial === 'string'
        ? (ctx?.extensionSettings?.connectionManager?.profiles || []).find(item => item?.id === profileOrSpecial)
        : profileOrSpecial;
    if (!p || typeof p !== 'object') return null;

    const api = String(p.api || '').toLowerCase();
    const customSnap = p['custom-connection'] && !p['custom-connection'].excluded
        ? p['custom-connection']
        : null;

    const baseUrl = String(
        customSnap?.settings?.custom_url
        || p['api-url']
        || p.custom_url
        || p.server_url
        || p.reverse_proxy
        || KNOWN_API_DEFAULT_URLS[api]
        || '',
    ).trim();

    const model = String(
        customSnap?.settings?.custom_model
        || p.model
        || '',
    ).trim();

    const cred = customSnap?.credential;
    const secretId = String(
        p['secret-id']
        || ((cred?.mode === 'reference' || cred?.mode === 'legacy-custom') ? (cred.id || '') : '')
        || '',
    ).trim();

    const secretKeyId = String(
        (cred?.mode === 'reference' && cred?.key ? cred.key : '')
        || KNOWN_API_SECRET_SLOTS[api]
        || '',
    ).trim();

    return {
        id: String(p.id || ''),
        name: String(p.name || p.id || 'Профиль'),
        api,
        baseUrl,
        model,
        secretId,
        secretKeyId,
    };
}

function collectTavernSavedUrls(ctx = getSTContext()) {
    const out = [];
    const seen = new Set();
    const pushUrl = (label, rawUrl) => {
        const clean = String(rawUrl || '').trim();
        if (!clean || !/^https?:\/\//i.test(clean) || seen.has(clean)) return;
        seen.add(clean);
        out.push({ label, url: clean });
    };

    const profiles = ctx?.extensionSettings?.connectionManager?.profiles || [];
    for (const p of profiles) {
        const resolved = resolveTavernProfileConnection(p, ctx);
        if (resolved?.baseUrl) {
            pushUrl(`Профиль: ${resolved.name}`, resolved.baseUrl);
        }
    }

    const oai = ctx?.chatCompletionSettings || {};
    pushUrl('ST Custom URL (текущий)', oai.custom_url);
    pushUrl('ST Reverse Proxy', oai.reverse_proxy);

    const serverUrls = ctx?.textCompletionSettings?.server_urls || {};
    for (const [backend, url] of Object.entries(serverUrls)) {
        pushUrl(`TextGen (${backend})`, url);
    }

    pushUrl('Google Gemini (OpenAI-compat)', 'https://generativelanguage.googleapis.com/v1beta/openai');
    pushUrl('Google Gemini Native (v1beta)', 'https://generativelanguage.googleapis.com/v1beta');
    pushUrl('OpenRouter (/api/v1)', 'https://openrouter.ai/api/v1');
    pushUrl('Локальный прокси (127.0.0.1:8000/v1)', 'http://127.0.0.1:8000/v1');
    return out;
}

let cachedSecretsEntries = null;
let slotPickerRefreshToken = 0;
const SLOT_PICKERS = [
    { prefix: 'sm_dec', slotKey: 'decisionSlot' },
    { prefix: 'sm_emb', slotKey: 'embeddingSlot' },
    { prefix: 'sm_arc', slotKey: 'archivistSlot' },
];
const slotModelStates = new Map();

function getSlotModelState(slotKey) {
    const settings = getSettings();
    const slot = settings[slotKey];
    // Credentials are compared only in memory, never serialized into a cache key or the DOM.
    const connection = Object.fromEntries(['profileId', 'baseUrl', 'protocol', 'apiKey', 'secretId', 'secretKeyId']
        .map(key => [key, String(slot[key] || '').trim()]));
    connection.useServerProxy = Boolean(settings.useServerProxy);
    let state = slotModelStates.get(slotKey);
    if (!state || Object.keys(connection).some(key => connection[key] !== state.connection[key])) {
        const changed = Boolean(state);
        if (changed) slot.cachedModels = [];
        state = { connection, request: null, status: slot.cachedModels?.length ? 'ready' : 'idle' };
        slotModelStates.set(slotKey, state);
        if (changed) saveSettings();
    }
    return state;
}

async function readTavernSecretsList(force = false) {
    if (cachedSecretsEntries && !force) return cachedSecretsEntries;
    const ctx = getSTContext();
    const fetchFn = globalThis.fetch;
    if (typeof fetchFn !== 'function') return [];
    try {
        const res = await fetchFn('/api/secrets/read', {
            method: 'POST',
            headers: {
                ...(ctx?.getRequestHeaders?.() || {}),
                'Content-Type': 'application/json',
            },
            body: '{}',
        });
        if (!res.ok) return [];
        const state = await res.json();
        const entries = [];
        for (const [slotKey, val] of Object.entries(state || {})) {
            if (Array.isArray(val)) {
                const shortName = slotKey.replace(/^api_key_/, '');
                for (const item of val) {
                    if (!item?.id) continue;
                    entries.push({
                        value: `id:${item.id}`,
                        secretId: String(item.id),
                        secretKeyId: slotKey,
                        label: `${shortName}: ${item.label || item.id.slice(0, 8)}${item.active ? ' ★' : ''}`,
                    });
                }
            } else if (val) {
                const shortName = slotKey.replace(/^api_key_/, '');
                entries.push({
                    value: `slot:${slotKey}`,
                    secretId: '',
                    secretKeyId: slotKey,
                    label: `${shortName} (активный ключ)`,
                });
            }
        }
        cachedSecretsEntries = entries;
        return entries;
    } catch {
        return [];
    }
}

function syncSelectOptions(selectEl, items, selectedValue = '') {
    if (!selectEl) return;
    const old = [...selectEl.options];
    const unchanged = old.length === items.length && items.every((item, i) =>
        old[i].value === item.value && old[i].textContent === item.label
        && (old[i].title || '') === (item.title || '')
        && (old[i].dataset.secretId || '') === (item.secretId || '')
        && (old[i].dataset.secretKeyId || '') === (item.secretKeyId || ''));
    if (!unchanged) {
        selectEl.replaceChildren(...items.map(item => {
            const opt = document.createElement('option');
            opt.value = item.value;
            opt.textContent = item.label;
            if (item.title) opt.title = item.title;
            if (item.secretId) opt.dataset.secretId = item.secretId;
            if (item.secretKeyId) opt.dataset.secretKeyId = item.secretKeyId;
            return opt;
        }));
    }
    const value = items.some(item => item.value === selectedValue) ? selectedValue : '';
    if (selectEl.value !== value) selectEl.value = value;
}

function renderSlotModels(prefix, slotKey) {
    const state = getSlotModelState(slotKey);
    const slot = getSettings()[slotKey];
    const models = Array.isArray(slot.cachedModels) ? slot.cachedModels : [];
    const loading = state.status === 'loading';
    const placeholder = models.length ? `Модели сервера (${models.length})`
        : loading ? 'Загрузка моделей…'
            : state.status === 'empty' ? 'Список пуст — введи имя ниже'
                : state.status === 'error' ? 'Не загружено — повторить ↻' : 'Загрузить список: ↻';
    const select = document.getElementById(`${prefix}_model_pick`);
    syncSelectOptions(select, [
        { value: '', label: placeholder },
        ...models.map(id => ({ value: id, label: id })),
    ], slot.model);
    select?.setAttribute('aria-busy', String(loading));
    const refresh = document.getElementById(`${prefix}_model_refresh`);
    if (refresh) {
        refresh.disabled = loading;
        refresh.classList.toggle('is-loading', loading);
    }
    const status = document.getElementById(`${prefix}_model_status`);
    if (status) {
        status.dataset.state = state.status;
        status.textContent = loading ? 'Загружаю список с сервера…'
            : state.status === 'error' ? `Не удалось обновить список. ${models.length ? 'Предыдущий список сохранён. ' : ''}Повтори ↻ или введи имя вручную.`
                : state.status === 'empty' ? 'Сервер вернул пустой список. Имя можно ввести вручную.'
                    : models.length ? `Моделей с сервера: ${models.length}. Можно выбрать из списка или ввести имя ниже.`
                        : 'Выбери профиль или нажми ↻. Ручной ввод доступен всегда.';
    }
}

async function refreshAllSlotPickers({ forceSecrets = false } = {}) {
    if (typeof document === 'undefined') return;
    const refreshToken = ++slotPickerRefreshToken;
    const secrets = await readTavernSecretsList(forceSecrets);
    if (refreshToken !== slotPickerRefreshToken) return;
    const ctx = getSTContext();
    const profiles = ctx?.extensionSettings?.connectionManager?.profiles || [];
    const savedUrls = collectTavernSavedUrls(ctx);

    for (const { prefix, slotKey } of SLOT_PICKERS) {
        const slot = getSettings()[slotKey];
        const profileItems = [
            { value: '', label: 'Вручную' },
            { value: '__current__', label: 'Текущее подключение ST' },
            ...profiles.filter(p => p?.id).map(p => ({ value: p.id, label: p.name || p.id })),
        ];
        if (slot.profileId && !profileItems.some(item => item.value === slot.profileId)) {
            profileItems.push({ value: slot.profileId, label: 'Сохранённый профиль (недоступен)' });
        }
        syncSelectOptions(document.getElementById(`${prefix}_profile`), profileItems, slot.profileId);
        syncSelectOptions(document.getElementById(`${prefix}_url_pick`), [
            { value: '', label: 'Сохранённые адреса ST…' },
            ...savedUrls.map(item => ({ value: item.url, label: item.label, title: item.url })),
        ], slot.baseUrl);

        const secretItems = [{ value: '', label: 'Без Secrets / свой ключ ниже' }, ...secrets];
        const secretValue = slot.secretId ? `id:${slot.secretId}` : slot.secretKeyId ? `slot:${slot.secretKeyId}` : '';
        if (secretValue && !secretItems.some(item => item.value === secretValue)) {
            secretItems.push({
                value: secretValue, secretId: slot.secretId, secretKeyId: slot.secretKeyId,
                label: slot.secretId ? 'Ключ выбранного профиля' : `Активный ключ ST (${slot.secretKeyId.replace(/^api_key_/, '')})`,
            });
        }
        syncSelectOptions(document.getElementById(`${prefix}_secret`), secretItems, secretValue);
        renderSlotModels(prefix, slotKey);
    }
}

function bindSlotConnectionPickers(prefix, slotKey) {
    const getSlot = () => getSettings()[slotKey];
    const input = suffix => document.getElementById(`${prefix}_${suffix}`);
    const profSel = input('profile');
    const profSyncBtn = input('profile_sync');
    const modelInput = input('model');
    getSlotModelState(slotKey);

    const syncInputs = () => {
        for (const [suffix, key] of [['url', 'baseUrl'], ['protocol', 'protocol'], ['key', 'apiKey'], ['model', 'model']]) {
            if (input(suffix)) input(suffix).value = getSlot()[key] || '';
        }
    };
    syncInputs();
    const refresh = () => {
        renderSlotModels(prefix, slotKey);
        saveSettings();
        void refreshAllSlotPickers();
    };
    const clearCredentials = slot => {
        slot.apiKey = '';
        slot.secretId = '';
        slot.secretKeyId = '';
    };
    const setUrl = value => {
        const slot = getSlot();
        const url = value.trim();
        if (url !== slot.baseUrl) {
            slot.profileId = '';
            clearCredentials(slot);
            slot.baseUrl = url;
        }
        syncInputs();
        refresh();
    };

    const loadModelsForSlot = async () => {
        const state = getSlotModelState(slotKey);
        const request = {};
        state.request = request;
        const isCurrent = () => getSlotModelState(slotKey) === state && state.request === request;
        if (!state.connection.baseUrl) {
            state.status = 'idle';
            renderSlotModels(prefix, slotKey);
            notifyToast('warning', 'Сначала выбери профиль или укажи Base URL');
            return;
        }
        state.status = 'loading';
        renderSlotModels(prefix, slotKey);
        try {
            const transport = await buildTransport({ useServerProxy: state.connection.useServerProxy });
            if (!isCurrent()) return;
            const models = await fetchAvailableModels({ slotConfig: { ...state.connection }, transport });
            if (!isCurrent()) return;
            getSlot().cachedModels = [...new Set((Array.isArray(models) ? models : [])
                .filter(id => typeof id === 'string').map(id => id.trim()).filter(Boolean))];
            state.status = getSlot().cachedModels.length ? 'ready' : 'empty';
            saveSettings();
        } catch {
            if (isCurrent()) state.status = 'error';
        } finally {
            // A stale response must not clear another request's spinner or error state.
            if (isCurrent()) renderSlotModels(prefix, slotKey);
        }
    };

    profSyncBtn?.addEventListener('click', async () => {
        profSyncBtn.classList.add('is-loading');
        profSyncBtn.disabled = true;
        try {
            await refreshAllSlotPickers({ forceSecrets: true });
        } finally {
            profSyncBtn.classList.remove('is-loading');
            profSyncBtn.disabled = false;
        }
    });
    profSel?.addEventListener('change', () => {
        const slot = getSlot();
        slot.profileId = profSel.value;
        if (slot.profileId) {
            const resolved = resolveTavernProfileConnection(slot.profileId);
            // Never send a previous endpoint's credentials to a newly selected profile.
            clearCredentials(slot);
            slot.baseUrl = resolved?.baseUrl || '';
            slot.secretId = resolved?.secretId || '';
            slot.secretKeyId = resolved?.secretKeyId || '';
            if (resolved?.model && (slotKey !== 'embeddingSlot' || !slot.model)) slot.model = resolved.model;
        }
        syncInputs();
        refresh();
        // Start before any async picker refresh can observe a different selection.
        if (slot.profileId && slot.baseUrl) void loadModelsForSlot();
    });
    input('url_pick')?.addEventListener('change', ev => {
        if (ev.target.value) setUrl(ev.target.value);
    });
    input('url')?.addEventListener('change', ev => setUrl(ev.target.value));
    for (const [suffix, key] of [['protocol', 'protocol'], ['key', 'apiKey']]) {
        input(suffix)?.addEventListener('change', ev => {
            getSlot()[key] = ev.target.value.trim();
            refresh();
        });
    }
    input('secret')?.addEventListener('change', ev => {
        const opt = ev.target.selectedOptions?.[0];
        const slot = getSlot();
        slot.secretId = opt?.dataset.secretId || '';
        slot.secretKeyId = opt?.dataset.secretKeyId || '';
        if (ev.target.value) slot.apiKey = '';
        syncInputs();
        refresh();
    });
    input('model_pick')?.addEventListener('change', ev => {
        if (!ev.target.value) return;
        getSlot().model = ev.target.value;
        if (modelInput) modelInput.value = ev.target.value;
        saveSettings();
    });
    modelInput?.addEventListener('change', () => {
        getSlot().model = modelInput.value.trim();
        modelInput.value = getSlot().model;
        renderSlotModels(prefix, slotKey);
        saveSettings();
    });
    input('model_refresh')?.addEventListener('click', () => { void loadModelsForSlot(); });
}

function bindControls() {
    const s = getSettings();

    // Segmented Tabs
    document.querySelectorAll('.sm-tab[data-sm-tab]').forEach(tabBtn => {
        tabBtn.addEventListener('click', () => {
            const target = tabBtn.getAttribute('data-sm-tab');
            document.querySelectorAll('.sm-tab[data-sm-tab]').forEach(b => b.classList.toggle('active', b === tabBtn));
            document.querySelectorAll('.sm-tab-pane[data-sm-pane]').forEach(p => {
                p.classList.toggle('active', p.getAttribute('data-sm-pane') === target);
            });
        });
    });

    const bindCheck = (id, get, set, after) => {
        const el = document.getElementById(id);
        if (!el) return;
        el.checked = Boolean(get());
        el.addEventListener('change', () => {
            set(el.checked);
            saveSettings();
            after?.();
        });
    };
    const bindVal = (id, get, set, parser = v => v, after) => {
        const el = document.getElementById(id);
        if (!el) return;
        el.value = get() ?? '';
        el.addEventListener('change', () => {
            set(parser(el.value));
            saveSettings();
            after?.();
        });
    };

    bindCheck('sm_enabled', () => getSettings().enabled, v => { getSettings().enabled = v; }, () => syncFloatingLauncherUi());
    bindCheck('sm_fab_enabled', () => getSettings().floatingButton?.enabled !== false, v => {
        getSettings().floatingButton = { ...(getSettings().floatingButton || {}), enabled: v };
    }, () => syncFloatingLauncherUi());
    document.getElementById('sm_storage_refresh_btn')?.addEventListener('click', async () => {
        const store = getStore();
        const active = await store.probePlugin(true);
        notifyToast(active ? 'success' : 'warning', active
            ? 'Серверный плагин Sillymory подключён'
            : 'Плагин не отвечает: проверь config.yaml и перезапусти SillyTavern');
        await refreshVaultUi();
    });
    document.getElementById('sm_fab_reset_btn')?.addEventListener('click', () => {
        const liveSettings = getSettings();
        liveSettings.floatingButton = { ...(liveSettings.floatingButton || {}), enabled: true, left: null, top: null };
        const fabCheck = document.getElementById('sm_fab_enabled');
        if (fabCheck) fabCheck.checked = true;
        saveSettings();
        syncFloatingLauncherUi();
        notifyToast('info', 'Позиция плавающей кнопки сброшена');
    });
    bindVal('sm_scope_mode', () => s.scopeMode, v => { s.scopeMode = v; });
    bindVal('sm_write_scope', () => s.writeScope, v => { s.writeScope = v; });
    bindVal('sm_inject_depth', () => s.injectDepth, v => { s.injectDepth = v; }, Number);
    bindVal('sm_inject_role', () => s.injectRole, v => { s.injectRole = v; });
    bindCheck('sm_use_server_proxy', () => getSettings().useServerProxy, v => { getSettings().useServerProxy = v; }, () => {
        for (const { prefix, slotKey } of SLOT_PICKERS) renderSlotModels(prefix, slotKey);
    });

    // Auto-Hide & Continuity Anchor controls
    bindCheck('sm_autohide_enabled', () => s.autoHide.enabled, v => { s.autoHide.enabled = v; }, refreshContextMeterUi);
    bindVal('sm_autohide_mode', () => s.autoHide.mode, v => { s.autoHide.mode = v; }, v => v, refreshContextMeterUi);
    bindVal('sm_autohide_percent', () => s.autoHide.thresholdPercent, v => { s.autoHide.thresholdPercent = v; }, Number, refreshContextMeterUi);
    bindVal('sm_autohide_tokens', () => s.autoHide.thresholdTokens, v => { s.autoHide.thresholdTokens = v; }, Number, refreshContextMeterUi);
    bindVal('sm_autohide_tail', () => s.autoHide.preserveRecentMessages, v => { s.autoHide.preserveRecentMessages = v; }, Number);
    bindVal('sm_autohide_ratio', () => s.autoHide.targetAfterHideRatio, v => { s.autoHide.targetAfterHideRatio = v; }, Number);
    bindVal('sm_autohide_maxctx', () => s.autoHide.fallbackMaxContextTokens, v => { s.autoHide.fallbackMaxContextTokens = v; }, Number, refreshContextMeterUi);
    bindCheck('sm_autohide_keep_first', () => s.autoHide.keepFirstMessage, v => { s.autoHide.keepFirstMessage = v; });
    bindCheck('sm_autohide_scene_sync', () => s.autoHide.preferSceneBoundary, v => { s.autoHide.preferSceneBoundary = v; });
    bindCheck('sm_inject_anchor', () => s.retrieval.injectSceneAnchor, v => { s.retrieval.injectSceneAnchor = v; });

    document.getElementById('sm_hide_now_btn')?.addEventListener('click', () => triggerManualAutoHide());
    document.getElementById('sm_unhide_last_btn')?.addEventListener('click', () => triggerUnhideRollback('last'));
    document.getElementById('sm_unhide_all_btn')?.addEventListener('click', () => triggerUnhideRollback('all'));
    document.getElementById('sm_open_studio_btn')?.addEventListener('click', () => openMemoryStudioModal());

    // Decision slot
    bindCheck('sm_dec_enabled', () => getSettings().decisionSlot.enabled, v => { getSettings().decisionSlot.enabled = v; });
    bindCheck('sm_dec_fallback', () => getSettings().decisionSlot.autoFallbackProtocol !== false, v => { getSettings().decisionSlot.autoFallbackProtocol = v; });
    bindSlotConnectionPickers('sm_dec', 'decisionSlot');

    // Embedding slot
    bindCheck('sm_emb_enabled', () => getSettings().embeddingSlot.enabled, v => { getSettings().embeddingSlot.enabled = v; });
    bindVal('sm_emb_dim', () => getSettings().embeddingSlot.dimensions, v => { getSettings().embeddingSlot.dimensions = v; }, Number);
    bindSlotConnectionPickers('sm_emb', 'embeddingSlot');

    // Archivist slot
    bindCheck('sm_auto_curate', () => getSettings().autoCurate, v => { getSettings().autoCurate = v; });
    bindSlotConnectionPickers('sm_arc', 'archivistSlot');

    refreshAllSlotPickers({ forceSecrets: false });

    // Retrieval & Organizer tuning
    bindVal('sm_recent_msgs', () => s.retrieval.recentMessagesCount, v => { s.retrieval.recentMessagesCount = v; }, Number);
    bindVal('sm_top_k', () => s.retrieval.topK, v => { s.retrieval.topK = v; }, Number);
    bindVal('sm_max_injected', () => s.retrieval.maxInjectedBlocks, v => { s.retrieval.maxInjectedBlocks = v; }, Number);
    bindVal('sm_dec_threshold', () => s.retrieval.decisionThreshold, v => { s.retrieval.decisionThreshold = v; }, Number);
    bindVal('sm_auto_inject_score', () => s.retrieval.autoInjectSemanticScore, v => { s.retrieval.autoInjectSemanticScore = v; }, Number);
    bindVal('sm_cooldown_turns', () => s.retrieval.cooldownTurns, v => { s.retrieval.cooldownTurns = v; }, Number);
    bindVal('sm_check_every', () => s.organizer.checkEveryMessages, v => { s.organizer.checkEveryMessages = v; }, Number);
    bindVal('sm_write_threshold', () => s.organizer.writeGateThreshold, v => { s.organizer.writeGateThreshold = v; }, Number);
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

    // Quick Vault Editor actions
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
            applied: [{ action: 'MANUAL_DELETE', file: name }],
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
        notifyToast('info', `Удалено: ${name}`);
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

function openSettingsDrawerInTavern() {
    if (typeof document === 'undefined') return;
    const ctx = getSTContext();
    if (typeof ctx?.openThirdPartyExtensionMenu === 'function') {
        try { ctx.openThirdPartyExtensionMenu(); } catch { /* ignore */ }
    } else {
        const topIcon = document.querySelector('#extensions-settings-button .drawer-toggle, #extensions-settings-button');
        if (topIcon && !document.getElementById('rm_extensions_block')?.classList.contains('openDrawer')) {
            topIcon.dispatchEvent(new MouseEvent('click', { bubbles: true }));
        }
    }
    const panel = document.getElementById('sillymory_settings');
    if (panel) {
        const content = panel.querySelector('.inline-drawer-content');
        const toggle = panel.querySelector('.inline-drawer-toggle');
        if (content && getComputedStyle(content).display === 'none') {
            toggle?.dispatchEvent(new MouseEvent('click', { bubbles: true }));
        }
        setTimeout(() => panel.scrollIntoView({ behavior: 'smooth', block: 'start' }), 90);
    }
}

function clampFabCoords(left, top, elWidth = 148, elHeight = 44) {
    if (typeof window === 'undefined') return { left, top };
    const viewport = window.visualViewport;
    const minL = (viewport?.offsetLeft || 0) + 12;
    const minT = (viewport?.offsetTop || 0) + 12;
    const maxL = Math.max(minL, minL + (viewport?.width || window.innerWidth) - elWidth - 24);
    const maxT = Math.max(minT, minT + (viewport?.height || window.innerHeight) - elHeight - 24);
    return {
        left: Math.min(maxL, Math.max(minL, Math.round(left))),
        top: Math.min(maxT, Math.max(minT, Math.round(top))),
    };
}

let fabViewportBound = false;
let fabSyncFrame = 0;

function scheduleFabSync() {
    if (fabSyncFrame) return;
    fabSyncFrame = requestAnimationFrame(() => {
        fabSyncFrame = 0;
        syncFloatingLauncherUi();
    });
}

function setFabPosition(fab, left, top) {
    for (const [property, value] of Object.entries({ right: 'auto', bottom: 'auto', left: `${left}px`, top: `${top}px` })) {
        fab.style.setProperty(property, value, 'important');
    }
}

function syncFloatingLauncherUi(precomputedMetrics = null) {
    if (typeof document === 'undefined' || !document.body) return;
    if (!fabViewportBound) {
        fabViewportBound = true;
        for (const event of ['resize', 'pageshow', 'focusin', 'focusout', 'load']) window.addEventListener(event, scheduleFabSync);
        window.visualViewport?.addEventListener('resize', scheduleFabSync);
        window.visualViewport?.addEventListener('scroll', scheduleFabSync);
        new MutationObserver(() => {
            if (!document.getElementById('sm_floating_launcher') && getSettings().floatingButton?.enabled !== false) scheduleFabSync();
        }).observe(document.body, { childList: true });
        const composer = document.getElementById('send_form');
        if (composer && typeof ResizeObserver !== 'undefined') new ResizeObserver(scheduleFabSync).observe(composer);
    }
    const settings = getSettings();
    let fab = document.getElementById('sm_floating_launcher');
    if (settings.floatingButton?.enabled === false) {
        fab?.remove();
        return;
    }

    // Keep the launcher in the top-level document. ST drawers can transform or clip descendants.
    if (fab && fab.parentElement !== document.body) document.body.appendChild(fab);

    if (!fab) {
        fab = document.createElement('button');
        fab.id = 'sm_floating_launcher';
        fab.type = 'button';
        fab.className = 'sm-fab';
        fab.title = 'Тап: Студия памяти · Долгий тап / Правый клик: Настройки · Можно перетаскивать';
        fab.setAttribute('aria-label', 'Sillymory: открыть или закрыть Студию памяти');
        fab.innerHTML = `
            <span class="sm-fab-orb" aria-hidden="true"><svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M12 5c-3-5-7-2-7 1-4 0-4 6-2 7-2 4 1 7 4 6 1 4 5 3 5 0V5Zm0 0c3-5 7-2 7 1 4 0 4 6 2 7 2 4-1 7-4 6-1 4-5 3-5 0M5 6c0 2 1 3 3 3m11-3c0 2-1 3-3 3M7 19v-4m10 4v-4"/></svg></span>
            <span id="sm_fab_pct_mini" class="sm-fab-mini-pct">0%</span>
            <span class="sm-fab-meta">
                <span class="sm-fab-title">Sillymory</span>
                <span id="sm_fab_sub" class="sm-fab-sub">Студия · 0%</span>
            </span>
        `;
        document.body.appendChild(fab);

        let dragging = false;
        let moved = false;
        let longPressFired = false;
        let longPressTimer = null;
        let startX = 0;
        let startY = 0;
        let origLeft = 0;
        let origTop = 0;

        const clearLongPress = () => {
            if (longPressTimer) {
                clearTimeout(longPressTimer);
                longPressTimer = null;
            }
        };

        fab.addEventListener('pointerdown', ev => {
            if (ev.button !== 0 && ev.pointerType === 'mouse') return;
            dragging = true;
            moved = false;
            longPressFired = false;
            const rect = fab.getBoundingClientRect();
            startX = ev.clientX;
            startY = ev.clientY;
            origLeft = rect.left;
            origTop = rect.top;
            fab.setPointerCapture?.(ev.pointerId);

            // Long-press (520ms without dragging) on touch opens Sillymory settings drawer!
            if (ev.pointerType !== 'mouse') {
                clearLongPress();
                longPressTimer = setTimeout(() => {
                    if (dragging && !moved) {
                        longPressFired = true;
                        dragging = false;
                        navigator.vibrate?.(18);
                        openSettingsDrawerInTavern();
                    }
                }, 520);
            }
        });

        fab.addEventListener('pointermove', ev => {
            if (!dragging) return;
            const dx = ev.clientX - startX;
            const dy = ev.clientY - startY;
            if (!moved && Math.hypot(dx, dy) < 8) return;
            clearLongPress();
            moved = true;
            fab.classList.add('is-dragging');
            const clamped = clampFabCoords(origLeft + dx, origTop + dy, fab.offsetWidth, fab.offsetHeight);
            setFabPosition(fab, clamped.left, clamped.top);
        });

        const finishDrag = ev => {
            clearLongPress();
            if (!dragging) return;
            dragging = false;
            fab.classList.remove('is-dragging');
            fab.releasePointerCapture?.(ev.pointerId);
            if (moved) {
                const rect = fab.getBoundingClientRect();
                const s = getSettings();
                const clamped = clampFabCoords(rect.left, rect.top, rect.width, rect.height);
                s.floatingButton = { ...(s.floatingButton || {}), enabled: true, left: clamped.left, top: clamped.top };
                saveSettings();
            }
        };
        fab.addEventListener('pointerup', finishDrag);
        fab.addEventListener('pointercancel', finishDrag);

        fab.addEventListener('click', ev => {
            if (moved || longPressFired) {
                ev.preventDefault();
                moved = false;
                longPressFired = false;
                return;
            }
            const existingModal = document.getElementById('sm_studio_modal');
            if (existingModal) existingModal.remove();
            else openMemoryStudioModal();
        });

        fab.addEventListener('contextmenu', ev => {
            ev.preventDefault();
            if (longPressFired) return;
            openSettingsDrawerInTavern();
        });

    }

    const phoneFab = window.matchMedia?.('(max-width: 768px), (pointer: coarse) and (max-width: 1100px)')?.matches;
    // Inline geometry survives missing/stale extension CSS and theme-wide button rules.
    const width = phoneFab ? 56 : 154;
    const height = phoneFab ? 56 : 48;
    const styles = {
        position: 'fixed', 'z-index': '2147483000', display: 'inline-flex', visibility: 'visible', opacity: '1',
        'pointer-events': 'auto', margin: '0', transform: 'none', 'box-sizing': 'border-box',
        width: `${width}px`, height: `${height}px`, 'min-width': '0', 'min-height': '0', 'max-width': 'none', 'max-height': 'none',
        padding: phoneFab ? '4px' : '6px 10px', gap: phoneFab ? '2px' : '8px', 'flex-direction': phoneFab ? 'column' : 'row',
        'border-radius': '999px', 'align-items': 'center', 'justify-content': 'center', 'touch-action': 'none',
        color: 'var(--SmartThemeBodyColor, #f1f3fa)', background: 'radial-gradient(circle at 20% 20%, #514080, #12141f)',
        border: '1px solid #8b6cff', 'box-shadow': '0 8px 24px #0008',
    };
    for (const [property, value] of Object.entries(styles)) fab.style.setProperty(property, value, 'important');
    const meta = fab.querySelector('.sm-fab-meta');
    meta.style.setProperty('display', phoneFab ? 'none' : 'flex', 'important');
    meta.style.flexDirection = 'column';
    meta.style.fontSize = '12px';
    const mini = fab.querySelector('.sm-fab-mini-pct');
    mini.style.setProperty('display', phoneFab ? 'block' : 'none', 'important');
    mini.style.fontSize = '10px';
    mini.style.lineHeight = '1';

    // A manual popover escapes transformed/clipped theme containers; older browsers use fixed positioning.
    if (typeof fab.showPopover === 'function') {
        fab.setAttribute('popover', 'manual');
        if (!fab.matches(':popover-open')) {
            try { fab.showPopover(); } catch { /* Fixed-position fallback. */ }
        }
    }
    if (!fab.classList.contains('is-dragging')) {
        const viewport = window.visualViewport;
        const right = (viewport?.offsetLeft || 0) + (viewport?.width || window.innerWidth);
        const bottom = (viewport?.offsetTop || 0) + (viewport?.height || window.innerHeight);
        const composer = document.getElementById('send_form')?.getBoundingClientRect();
        const dockBottom = composer?.height && composer.top > (viewport?.offsetTop || 0) && composer.top < bottom
            ? composer.top - 12 : bottom - 80;
        const saved = Number.isFinite(settings.floatingButton.left) && Number.isFinite(settings.floatingButton.top);
        const position = clampFabCoords(saved ? settings.floatingButton.left : right - width - 12,
            saved ? settings.floatingButton.top : dockBottom - height, width, height);
        setFabPosition(fab, position.left, position.top);
    }
    fab.classList.toggle('is-disabled', !settings.enabled);
    const metrics = precomputedMetrics || measureChatContext(getSTContext()?.chat || [], {
        maxContextTokens: getActiveMaxContextTokens(settings),
        staticOverheadTokens: getStaticCardOverheadTokens(),
        config: settings.autoHide,
    });
    const subEl = fab.querySelector('#sm_fab_sub');
    if (subEl) {
        subEl.textContent = settings.enabled
            ? `Контекст: ${metrics.fillPercentOfMax}%`
            : 'Выключено';
    }
    const miniPctEl = fab.querySelector('#sm_fab_pct_mini');
    if (miniPctEl) {
        miniPctEl.textContent = settings.enabled ? `${metrics.fillPercentOfMax}%` : 'OFF';
    }
}

function attachWandMenuButtons() {
    const wandMenu = document.getElementById('extensionsMenu');
    if (!wandMenu) return;

    if (!document.getElementById('sm_wand_studio')) {
        const studioItem = document.createElement('div');
        studioItem.id = 'sm_wand_studio';
        studioItem.className = 'list-group-item flex-container flexGap5 interactable';
        studioItem.innerHTML = '<div class="fa-solid fa-diagram-project extensionsMenuExtensionButton"></div><span>Sillymory: Студия памяти (.md)</span>';
        studioItem.addEventListener('click', () => openMemoryStudioModal());
        wandMenu.appendChild(studioItem);
    }

    if (!document.getElementById('sm_wand_item')) {
        const item = document.createElement('div');
        item.id = 'sm_wand_item';
        item.className = 'list-group-item flex-container flexGap5 interactable';
        item.innerHTML = '<div class="fa-solid fa-brain extensionsMenuExtensionButton"></div><span>Sillymory: Обновить память чата</span>';
        item.addEventListener('click', () => triggerBackgroundCurator({ forceRun: true }));
        wandMenu.appendChild(item);
    }

    if (!document.getElementById('sm_wand_unhide')) {
        const unhideItem = document.createElement('div');
        unhideItem.id = 'sm_wand_unhide';
        unhideItem.className = 'list-group-item flex-container flexGap5 interactable';
        unhideItem.innerHTML = '<div class="fa-solid fa-rotate-left extensionsMenuExtensionButton"></div><span>Sillymory: Откатить последний авто-хайд</span>';
        unhideItem.addEventListener('click', () => triggerUnhideRollback('last'));
        wandMenu.appendChild(unhideItem);
    }
}

// Boot inside SillyTavern browser UI (no-op when imported inside Node unit tests)
if (typeof window !== 'undefined' && typeof document !== 'undefined') {
    let bootPromise = null;
    const boot = async () => {
        if (bootPromise) return bootPromise;
        bootPromise = (async () => {
            const ctx = getSTContext();
            // Create the launcher before the optional settings drawer: a slow/blocked HTML fetch must not hide it.
            syncFloatingLauncherUi();
            const settingsUrl = new URL('./settings.html', import.meta.url).href;
            const response = await fetch(settingsUrl);
            if (!response.ok) throw new Error(`settings.html HTTP ${response.status}`);
            const html = await response.text();
            const container = document.getElementById('extensions_settings2') || document.getElementById('extensions_settings');
            if (!container) throw new Error('SillyTavern extensions settings container is not ready');
            if (!document.getElementById('sillymory_settings')) container.insertAdjacentHTML('beforeend', html);

            bindControls();
            attachWandMenuButtons();
            syncFloatingLauncherUi();
            if (ctx?.eventSource && ctx?.event_types) {
                ctx.eventSource.on(ctx.event_types.CHAT_CHANGED, () => {
                    setPromptInjection('', getSettings());
                    lastInjectedBlocks = [];
                    runtimeCorpusIndex.clear();
                    refreshVaultUi();
                });
                ctx.eventSource.on(ctx.event_types.MESSAGE_RECEIVED, () => {
                    triggerBackgroundCurator({ forceRun: false });
                });
                if (ctx.event_types.MESSAGE_SENT) {
                    ctx.eventSource.on(ctx.event_types.MESSAGE_SENT, () => refreshContextMeterUi());
                }
                if (ctx.event_types.SETTINGS_UPDATED) {
                    ctx.eventSource.on(ctx.event_types.SETTINGS_UPDATED, () => {
                        refreshContextMeterUi();
                        refreshAllSlotPickers({ forceSecrets: false });
                    });
                }
                if (ctx.event_types.CHATCOMPLETION_SOURCE_CHANGED) {
                    ctx.eventSource.on(ctx.event_types.CHATCOMPLETION_SOURCE_CHANGED, () => {
                        refreshContextMeterUi();
                        refreshAllSlotPickers({ forceSecrets: false });
                    });
                }
                if (ctx.event_types.CONNECTION_PROFILE_LOADED) {
                    ctx.eventSource.on(ctx.event_types.CONNECTION_PROFILE_LOADED, () => {
                        refreshContextMeterUi();
                        refreshAllSlotPickers({ forceSecrets: false });
                    });
                }
            }
            // A vault/network error must not prevent settings and launcher event subscriptions.
            refreshVaultUi().catch(err => console.warn('[Sillymory] Vault UI unavailable:', err));
            console.log(`[Sillymory] Loaded (${EXTENSION_FOLDER})`);
        })().catch(err => {
            bootPromise = null;
            console.error('[Sillymory] Initialization failed:', err);
        });
        return bootPromise;
    };
    if (globalThis.jQuery) globalThis.jQuery(boot);
    else if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot, { once: true });
    else boot();
    window.addEventListener('pageshow', () => { if (!document.getElementById('sillymory_settings')) boot(); }, { once: false });
    const retryBoot = () => { if (!document.getElementById('sillymory_settings')) boot(); };
    window.setTimeout(retryBoot, 800);
    window.setTimeout(retryBoot, 2500);
}

export { applyMemoryOperations, undoMemoryTransaction };
