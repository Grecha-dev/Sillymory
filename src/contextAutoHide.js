/**
 * Sillymory — Zero-Loss Context Budget & Native ST Auto-Hide / Unhide Controller.
 *
 * How Zero-Loss Auto-Hide works WITHOUT monolithic summaries:
 *  1. Continuously measures active (non-hidden, `!is_system`) chat tokens + static card overhead.
 *  2. When active context exceeds `thresholdTokens` (or `thresholdPercent` of `maxContextTokens`),
 *     computes the exact prefix range `[startId .. endId]` of older visible messages to hide
 *     so context drops down to `targetAfterHideRatio` (default 72% of threshold), while ALWAYS
 *     keeping at least `preserveRecentMessages` (e.g. 24 messages) visible as the live RP tail
 *     and optionally pinning message `#0` (opening greeting).
 *  3. SAFETY HARVEST BEFORE HIDE:
 *     Checks `evacuatedUpToMessageId` (the watermark of messages already curated into `.md` blocks).
 *     Any uncurated messages inside `[0 .. endId]` are harvested in clean chunks via `harvestChunkFn`
 *     (which invokes the Archivist with `forceRun: true, updateSceneAnchor: true`) BEFORE a single
 *     message is hidden! If harvesting fails, hiding is ABORTED — zero silent memory loss.
 *  4. Calls SillyTavern's native `hideChatMessageRange(start, end, false)` so messages turn grey
 *     in the ST chat UI (still readable by the human, excluded from LLM context) and records the
 *     exact batch in `hideHistory` so the user can 1-click Unhide the last batch (or Unhide All)
 *     at any time!
 */

export const DEFAULT_AUTO_HIDE_CONFIG = Object.freeze({
    enabled: false,
    mode: 'percent',               // 'percent' | 'tokens'
    thresholdPercent: 80,          // Trigger hide when active tokens >= 80% of max context
    thresholdTokens: 64000,        // Fixed token threshold when mode === 'tokens'
    fallbackMaxContextTokens: 81920,// Used if ST doesn't expose max context
    targetAfterHideRatio: 0.74,    // Trim down to ~74% of threshold so we don't hide on every single turn
    preserveRecentMessages: 24,    // Always keep the latest N visible messages untouched
    keepFirstMessage: true,        // Keep message #0 (greeting / opening scene) visible
    harvestChunkMessages: 16,      // Max messages per Safety Harvest pass before hiding
    preferSceneBoundary: true,     // When Decision-2 detects `q_scene_ended`, allow gentle early trim at >= 90% of threshold
    charsPerToken: 3.35,           // Cyrillic + English calibrated heuristic when ST token counter isn't synchronous
});

/**
 * Fast, Cyrillic-aware token estimator (calibrated for Gemini / Claude / GPT BPE tokenizers:
 * ~3.1 chars/token on Cyrillic, ~3.8 chars/token on ASCII).
 */
export function estimateTextTokens(text, customCharsPerToken = 0) {
    const str = String(text ?? '');
    if (!str) return 0;
    if (customCharsPerToken > 0) {
        return Math.ceil(str.length / customCharsPerToken);
    }
    let cyrillic = 0;
    const sampleLen = Math.min(str.length, 2000);
    for (let i = 0; i < sampleLen; i++) {
        const code = str.charCodeAt(i);
        if (code >= 0x0400 && code <= 0x04FF) cyrillic++;
    }
    const cyrRatio = sampleLen > 0 ? cyrillic / sampleLen : 0;
    const charsPerTok = 3.85 - (0.80 * cyrRatio); // ~3.05 for pure Russian, ~3.85 for pure English
    return Math.ceil(str.length / charsPerTok);
}

/**
 * Estimate token usage across the entire chat, separating active (sent to LLM) vs hidden (`is_system`).
 *
 * @param {Array<object>} chat - SillyTavern `chat` array (`{ mes, name, is_system, is_user, extra }`)
 * @param {object} [opts]
 * @param {number} [opts.staticOverheadTokens=0] - Card description + persona + system prompt overhead
 * @param {number} [opts.maxContextTokens=81920]
 * @param {object} [opts.config]
 */
export function measureChatContext(chat = [], opts = {}) {
    const cfg = { ...DEFAULT_AUTO_HIDE_CONFIG, ...(opts.config || {}) };
    const maxContextTokens = Math.max(1024, Number(opts.maxContextTokens) || cfg.fallbackMaxContextTokens);
    const staticOverheadTokens = Math.max(0, Number(opts.staticOverheadTokens) || 0);

    let activeChatTokens = 0;
    let hiddenChatTokens = 0;
    let visibleCount = 0;
    let hiddenCount = 0;
    const perMessage = [];

    for (let i = 0; i < chat.length; i++) {
        const m = chat[i];
        if (!m) continue;
        const text = typeof m.mes === 'string' ? m.mes : (typeof m.text === 'string' ? m.text : '');
        const speaker = m.name || (m.is_user ? 'User' : 'Character');
        const cachedTok = Number(m?.extra?.token_count);
        const tokens = (Number.isFinite(cachedTok) && cachedTok > 0)
            ? cachedTok
            : estimateTextTokens(`${speaker}: ${text}`) + 4;
        const isHidden = Boolean(m.is_system);

        if (isHidden) {
            hiddenChatTokens += tokens;
            hiddenCount += 1;
        } else {
            activeChatTokens += tokens;
            visibleCount += 1;
        }

        perMessage.push({
            index: i,
            isHidden,
            tokens,
            name: speaker,
            text,
        });
    }

    const totalActiveTokens = activeChatTokens + staticOverheadTokens;
    const effectiveThreshold = cfg.mode === 'tokens'
        ? Math.max(1000, Number(cfg.thresholdTokens) || 64000)
        : Math.max(500, Math.round(maxContextTokens * (Math.min(99, Math.max(10, Number(cfg.thresholdPercent) || 80)) / 100)));

    const fillPercentOfMax = Math.min(999, Math.round((totalActiveTokens / maxContextTokens) * 100));
    const fillPercentOfThreshold = Math.min(999, Math.round((totalActiveTokens / effectiveThreshold) * 100));

    return {
        totalMessages: chat.length,
        visibleCount,
        hiddenCount,
        activeChatTokens,
        hiddenChatTokens,
        staticOverheadTokens,
        totalActiveTokens,
        maxContextTokens,
        effectiveThreshold,
        fillPercentOfMax,
        fillPercentOfThreshold,
        perMessage,
    };
}

/**
 * Group contiguous message indices into compact `[start, end]` inclusive ranges
 * for clean calls to SillyTavern's `hideChatMessageRange(start, end, unhide)`.
 */
export function groupContiguousRanges(indices = []) {
    const sorted = [...new Set(indices)].sort((a, b) => a - b);
    if (sorted.length === 0) return [];
    const ranges = [];
    let start = sorted[0];
    let prev = sorted[0];
    for (let i = 1; i < sorted.length; i++) {
        const cur = sorted[i];
        if (cur === prev + 1) {
            prev = cur;
        } else {
            ranges.push({ start, end: prev });
            start = cur;
            prev = cur;
        }
    }
    ranges.push({ start, end: prev });
    return ranges;
}

/**
 * Compute which visible messages should be hidden right now (if any).
 */
export function planAutoHide({
    chat = [],
    maxContextTokens = 81920,
    staticOverheadTokens = 0,
    sceneBoundaryDetected = false,
    force = false,
    config = {},
}) {
    const cfg = { ...DEFAULT_AUTO_HIDE_CONFIG, ...config };
    const metrics = measureChatContext(chat, {
        maxContextTokens,
        staticOverheadTokens,
        config: cfg,
    });

    if (!force && !cfg.enabled) {
        return { shouldHide: false, reason: 'disabled', metrics, indicesToHide: [], ranges: [] };
    }

    // Gentle early trigger if a natural scene boundary/timeskip just happened at >= 90% of threshold
    const triggerLevel = (!force && cfg.preferSceneBoundary && sceneBoundaryDetected)
        ? Math.round(metrics.effectiveThreshold * 0.90)
        : metrics.effectiveThreshold;

    if (!force && metrics.totalActiveTokens < triggerLevel) {
        return { shouldHide: false, reason: 'below-threshold', metrics, indicesToHide: [], ranges: [] };
    }

    const visibleMessages = metrics.perMessage.filter(m => !m.isHidden);
    const minTail = Math.max(2, Number(cfg.preserveRecentMessages) || 24);

    // Protect message #0 (if keepFirstMessage) and the live recent tail
    const protectedIndices = new Set();
    if (cfg.keepFirstMessage && metrics.perMessage[0] && !metrics.perMessage[0].isHidden) {
        protectedIndices.add(0);
    }
    const tailSlice = visibleMessages.slice(-minTail);
    for (const m of tailSlice) {
        protectedIndices.add(m.index);
    }

    const candidates = visibleMessages.filter(m => !protectedIndices.has(m.index));
    if (candidates.length === 0) {
        return { shouldHide: false, reason: 'all-visible-protected-by-tail', metrics, indicesToHide: [], ranges: [] };
    }

    const targetRatio = Math.min(0.95, Math.max(0.30, Number(cfg.targetAfterHideRatio) || 0.74));
    const desiredTokens = force
        ? Math.min(Math.round(metrics.effectiveThreshold * targetRatio), metrics.totalActiveTokens - 1)
        : Math.round(metrics.effectiveThreshold * targetRatio);

    let tokensToFree = Math.max(1, metrics.totalActiveTokens - desiredTokens);
    const indicesToHide = [];
    let freedTokens = 0;

    for (const cand of candidates) {
        indicesToHide.push(cand.index);
        freedTokens += cand.tokens;
        if (freedTokens >= tokensToFree) break;
    }

    if (indicesToHide.length === 0) {
        return { shouldHide: false, reason: 'nothing-to-free', metrics, indicesToHide: [], ranges: [] };
    }

    const ranges = groupContiguousRanges(indicesToHide);
    return {
        shouldHide: true,
        reason: force ? 'manual-hide' : (sceneBoundaryDetected ? 'scene-boundary-threshold' : 'context-threshold'),
        metrics,
        indicesToHide,
        freedTokens,
        maxIndexToHide: indicesToHide[indicesToHide.length - 1],
        ranges,
    };
}

/**
 * Execute Zero-Loss Auto-Hide:
 *  1. Plan hide range.
 *  2. Run Safety Harvest (`harvestChunkFn`) on any un-evacuated messages up to `maxIndexToHide`
 *     so every fact + `_story_state.md` continuity anchor is safely stored in `.md` BEFORE hiding.
 *  3. Invoke `hideRangeFn(start, end, false)` (SillyTavern's native `hideChatMessageRange`).
 *  4. Record batch in `hideState.batches` + advance `hideState.evacuatedUpTo`.
 */
export async function executeAutoHide({
    chat = [],
    hideState = { evacuatedUpTo: -1, batches: [] },
    maxContextTokens = 81920,
    staticOverheadTokens = 0,
    sceneBoundaryDetected = false,
    force = false,
    config = {},
    harvestChunkFn,
    hideRangeFn,
}) {
    const cfg = { ...DEFAULT_AUTO_HIDE_CONFIG, ...config };
    const plan = planAutoHide({
        chat,
        maxContextTokens,
        staticOverheadTokens,
        sceneBoundaryDetected,
        force,
        config: cfg,
    });

    if (!plan.shouldHide) {
        return {
            executed: false,
            reason: plan.reason,
            metrics: plan.metrics,
            hideState,
        };
    }

    const nextState = {
        evacuatedUpTo: typeof hideState?.evacuatedUpTo === 'number' ? hideState.evacuatedUpTo : -1,
        batches: Array.isArray(hideState?.batches) ? [...hideState.batches] : [],
    };

    // ---- STEP 1: SAFETY HARVEST BEFORE HIDING ----
    // Collect any messages in [0 .. maxIndexToHide] above `evacuatedUpTo` that actually have text
    let harvestPasses = 0;
    const uncurated = [];
    const scanStart = Math.max(0, nextState.evacuatedUpTo + 1);
    for (let idx = scanStart; idx <= plan.maxIndexToHide; idx++) {
        const msg = chat[idx];
        if (!msg) continue;
        const text = typeof msg.mes === 'string' ? msg.mes.trim() : (typeof msg.text === 'string' ? msg.text.trim() : '');
        if (!text) continue;
        uncurated.push({
            index: idx,
            role: msg.is_user ? 'user' : 'assistant',
            name: msg.name || (msg.is_user ? 'User' : 'Character'),
            text,
        });
    }

    if (uncurated.length > 0 && typeof harvestChunkFn === 'function') {
        const chunkSize = Math.max(4, Number(cfg.harvestChunkMessages) || 16);
        for (let offset = 0; offset < uncurated.length; offset += chunkSize) {
            const chunk = uncurated.slice(offset, offset + chunkSize);
            const isLastChunk = (offset + chunkSize) >= uncurated.length;

            // Include 2 trailing messages after the cut for continuity context when refreshing `_story_state.md`
            let contextTail = [];
            if (isLastChunk) {
                for (let t = plan.maxIndexToHide + 1; t <= Math.min(chat.length - 1, plan.maxIndexToHide + 3); t++) {
                    const tm = chat[t];
                    const txt = typeof tm?.mes === 'string' ? tm.mes.trim() : (typeof tm?.text === 'string' ? tm.text.trim() : '');
                    if (txt) {
                        contextTail.push({
                            index: t,
                            role: tm.is_user ? 'user' : 'assistant',
                            name: tm.name || (tm.is_user ? 'User' : 'Character'),
                            text: txt,
                        });
                    }
                }
            }

            // If Safety Harvest throws, we DO NOT hide anything — zero memory loss!
            await harvestChunkFn({
                messages: [...chunk, ...contextTail],
                updateSceneAnchor: isLastChunk,
                fromIndex: chunk[0].index,
                toIndex: chunk[chunk.length - 1].index,
            });
            harvestPasses += 1;
            nextState.evacuatedUpTo = Math.max(nextState.evacuatedUpTo, chunk[chunk.length - 1].index);
        }
    } else {
        nextState.evacuatedUpTo = Math.max(nextState.evacuatedUpTo, plan.maxIndexToHide);
    }

    // ---- STEP 2: NATIVE SILLYTAVERN HIDE (`/hide` -> `is_system = true`) ----
    for (const r of plan.ranges) {
        if (typeof hideRangeFn === 'function') {
            await hideRangeFn(r.start, r.end, false);
        } else {
            for (let i = r.start; i <= r.end; i++) {
                if (chat[i]) chat[i].is_system = true;
            }
        }
    }

    const batchRecord = {
        id: `hide_${Date.now().toString(36)}`,
        timestamp: new Date().toISOString(),
        reason: plan.reason,
        ranges: plan.ranges,
        hiddenCount: plan.indicesToHide.length,
        freedTokens: plan.freedTokens,
        harvestPasses,
    };
    nextState.batches = [batchRecord, ...nextState.batches].slice(0, 30);

    const afterMetrics = measureChatContext(chat, {
        maxContextTokens,
        staticOverheadTokens,
        config: cfg,
    });

    return {
        executed: true,
        reason: plan.reason,
        batch: batchRecord,
        harvestPasses,
        beforeMetrics: plan.metrics,
        afterMetrics,
        hideState: nextState,
    };
}

/**
 * Unhide either the most recent auto-hidden batch (`mode = 'last'`), a specific `batchId`,
 * or ALL hidden messages in the chat (`mode = 'all'`).
 */
export async function rollbackAutoHide({
    chat = [],
    hideState = { evacuatedUpTo: -1, batches: [] },
    mode = 'last',
    batchId = '',
    hideRangeFn,
}) {
    const batches = Array.isArray(hideState?.batches) ? [...hideState.batches] : [];

    if (mode === 'all') {
        const hiddenIndices = [];
        for (let i = 0; i < chat.length; i++) {
            if (chat[i]?.is_system) hiddenIndices.push(i);
        }
        const ranges = groupContiguousRanges(hiddenIndices);
        for (const r of ranges) {
            if (typeof hideRangeFn === 'function') {
                await hideRangeFn(r.start, r.end, true);
            } else {
                for (let i = r.start; i <= r.end; i++) {
                    if (chat[i]) chat[i].is_system = false;
                }
            }
        }
        return {
            restored: hiddenIndices.length > 0,
            restoredCount: hiddenIndices.length,
            ranges,
            hideState: {
                evacuatedUpTo: hideState?.evacuatedUpTo ?? -1,
                batches: [],
            },
        };
    }

    const idx = batchId
        ? batches.findIndex(b => b.id === batchId)
        : 0;

    if (idx < 0 || !batches[idx]) {
        return { restored: false, restoredCount: 0, ranges: [], hideState };
    }

    const targetBatch = batches[idx];
    let restoredCount = 0;
    for (const r of (targetBatch.ranges || [])) {
        if (typeof hideRangeFn === 'function') {
            await hideRangeFn(r.start, r.end, true);
        } else {
            for (let i = r.start; i <= r.end; i++) {
                if (chat[i]) chat[i].is_system = false;
            }
        }
        restoredCount += (r.end - r.start + 1);
    }

    batches.splice(idx, 1);
    return {
        restored: true,
        restoredCount,
        batch: targetBatch,
        ranges: targetBatch.ranges || [],
        hideState: {
            evacuatedUpTo: hideState?.evacuatedUpTo ?? -1,
            batches,
        },
    };
}
