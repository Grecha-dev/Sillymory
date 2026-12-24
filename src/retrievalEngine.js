/**
 * Sillymory — Hybrid Retrieval Engine (Hooks + Incremental Embeddings + Conditional Decision Gate + Cooldown + Wiki-Links).
 *
 * Key properties:
 *  - NO permanent memory index in the main RP model's prompt! Zero idle token overhead even with 1,000+ memories.
 *  - Incremental content-hash embedding cache: unchanged blocks are NEVER re-embedded.
 *  - Unicode-aware Hook matcher (supports Russian/Cyrillic inflections via prefix stemming + exact phrase boundaries).
 *  - Semantic Top-K retrieval over last 3–5 chat messages.
 *  - Conditional Gemini Decision-2 Gate:
 *      * Candidates above `autoInjectScore` bypass Decision (0 extra latency).
 *      * Candidates below `minCandidateScore` are discarded immediately.
 *      * Ambiguous candidates are evaluated in a SINGLE parallel prefill pass (`0` output tokens).
 *  - Cooldown tracker prevents injecting the same memory block 10 turns in a row (unless explicitly re-triggered above override threshold).
 *  - 1-hop `[[wiki-link]]` neighbor expansion surfaces linked sub-memories when an index or cross-referenced block hits.
 */

import { contentHash, parseMarkdownDocument, summarizeBlock, toWikiStem } from './markdownBlocks.js';
import { cosineSimilarity, embedTexts, evaluateDecisions } from './apiClients.js';

export const DEFAULT_RETRIEVAL_CONFIG = Object.freeze({
    recentMessagesCount: 4,       // Embed/scan last 3-5 messages
    topK: 6,                      // Top-K semantic candidates
    maxHookCandidates: 6,         // Max hook-matched candidates
    maxInjectedBlocks: 5,         // Cap injected blocks per turn
    maxInjectedChars: 6000,       // Token/char budget for injected memories
    minSemanticScore: 0.34,       // Below this cosine score, ignore semantic hit
    autoInjectSemanticScore: 0.86,// Above this cosine score, auto-inject without calling Decision
    autoInjectExactHook: false,   // If true, exact hook hits bypass Decision; if false, Decision verifies scene appropriateness
    decisionThreshold: 0.58,      // Calibrated Decision-2 probability threshold (0..1)
    cooldownTurns: 4,             // Don't re-inject same block within N turns
    cooldownOverrideScore: 0.90,  // Override cooldown only if ultra-relevant
    enableHooks: true,
    enableEmbeddings: true,
    enableDecisionGate: true,
    followWikiLinks: true,        // Expand 1-hop [[wiki-links]] into candidate pool
    injectSceneAnchor: true,      // Auto-inject compact _story_state.md anchor when messages have been hidden
});

export const STORY_STATE_FILE = '_story_state.md';

/**
 * Build a searchable index of active blocks across loaded scopes (`chat`, `character`).
 *
 * @param {Array<{ scope: 'chat'|'character', fileName: string, content: string }>} rawFiles
 * @returns {{
 *   documents: Array<object>,
 *   blocks: Array<{
 *     uid: string,
 *     scope: 'chat'|'character',
 *     fileName: string,
 *     stem: string,
 *     docTitle: string,
 *     id: string,
 *     text: string,
 *     hash: string,
 *     hooks: string[],
 *     links: string[],
 *     embedText: string,
 *   }>,
 *   byStem: Map<string, Array<object>>,
 * }}
 */
/**
 * Compile a single parsed file entry into block items + precompiled hook regexes.
 */
function compileDocumentEntry(scope, fileName, content) {
    const doc = parseMarkdownDocument(content, fileName);
    const stem = toWikiStem(doc.fileName).toLowerCase();
    const docWithScope = {
        scope,
        ...doc,
        compiledIndexHooks: (!doc.meta.archived && doc.meta.kind === 'index')
            ? compileHookMatchers(dedupeStrings([...doc.meta.hooks, doc.title]))
            : null,
    };

    const docBlocks = [];
    let anchorEntry = null;
    let indexStemEntry = null;

    if (!doc.meta.archived) {
        if (doc.meta.kind === 'anchor' || doc.fileName.toLowerCase() === STORY_STATE_FILE) {
            anchorEntry = { scope, doc };
        } else if (doc.meta.kind === 'index') {
            indexStemEntry = { scope, doc, isIndex: true, links: doc.meta.links };
        } else {
            for (const block of doc.blocks) {
                const combinedHooks = dedupeStrings([
                    ...doc.meta.hooks,
                    ...(doc.title ? [doc.title] : []),
                    ...block.hooks,
                ]);
                const combinedLinks = dedupeStrings([...doc.meta.links, ...block.links]);
                const uid = `${scope}:${doc.fileName}#${block.id}`;
                const embedText = doc.title ? `${doc.title}: ${block.text}` : block.text;
                docBlocks.push({
                    uid,
                    scope,
                    fileName: doc.fileName,
                    stem,
                    docTitle: doc.title,
                    id: block.id,
                    text: block.text,
                    hash: block.hash,
                    hooks: combinedHooks,
                    compiledHooks: compileHookMatchers(combinedHooks),
                    links: combinedLinks,
                    embedText,
                });
            }
        }
    }

    return {
        scope,
        fileName: doc.fileName,
        stem,
        rawRef: content,
        rawLen: content.length,
        rawHash: contentHash(content),
        docWithScope,
        docBlocks,
        anchorEntry,
        indexStemEntry,
    };
}

/**
 * Assemble the aggregated `{ documents, blocks, anchors, byStem }` view from compiled per-file records.
 */
function assembleCorpusFromCompiled(compiledList) {
    const documents = [];
    const blocks = [];
    const anchors = [];
    const byStem = new Map();

    for (const rec of compiledList) {
        documents.push(rec.docWithScope);
        if (rec.docWithScope.meta.archived) continue;

        if (!byStem.has(rec.stem)) byStem.set(rec.stem, []);

        if (rec.anchorEntry) {
            anchors.push(rec.anchorEntry);
            continue;
        }
        if (rec.indexStemEntry) {
            byStem.get(rec.stem).push(rec.indexStemEntry);
            continue;
        }
        for (const item of rec.docBlocks) {
            blocks.push(item);
            byStem.get(rec.stem).push(item);
        }
    }

    return { documents, blocks, anchors, byStem };
}

export function buildMemoryCorpus(rawFiles = []) {
    const compiled = [];
    for (const entry of rawFiles) {
        if (!entry?.content) continue;
        const scope = entry.scope === 'character' ? 'character' : 'chat';
        compiled.push(compileDocumentEntry(scope, entry.fileName, entry.content));
    }
    return {
        ...assembleCorpusFromCompiled(compiled),
        cacheStats: {
            totalFiles: compiled.length,
            reparsedFiles: compiled.length,
            reusedFiles: 0,
            unchangedHit: false,
        },
    };
}

/**
 * Incremental Corpus Index for large vaults (500–5,000+ `.md` files):
 *  - Caches parsed ASTs, block hashes, `[[wiki-links]]`, and precompiled Unicode/Cyrillic hook regexes per `${scope}:${fileName}`.
 *  - Fast reference/hash diff: if 0 files changed since last turn, returns the existing corpus snapshot in `O(1)`
 *    without reparsing Markdown or rebuilding arrays/maps!
 *  - If 1–2 files changed out of 2,000, reparses ONLY those 1–2 files and reuses the other 1,998 compiled records!
 */
export class IncrementalCorpusIndex {
    constructor() {
        /** @type {Map<string, ReturnType<typeof compileDocumentEntry>>} */
        this._records = new Map();
        this._orderedKeys = [];
        this._cachedSnapshot = null;
    }

    clear() {
        this._records.clear();
        this._orderedKeys = [];
        this._cachedSnapshot = null;
    }

    get size() {
        return this._records.size;
    }

    /**
     * Sync index against `rawFiles` (`Array<{ scope, fileName, content }>`) and return the up-to-date corpus + `cacheStats`.
     */
    sync(rawFiles = []) {
        let reparsedFiles = 0;
        let reusedFiles = 0;
        let orderChanged = false;
        const nextKeys = [];
        const seenKeys = new Set();

        for (const entry of rawFiles) {
            if (!entry?.content) continue;
            const scope = entry.scope === 'character' ? 'character' : 'chat';
            const key = `${scope}:${entry.fileName}`;
            if (seenKeys.has(key)) continue;
            seenKeys.add(key);

            const idx = nextKeys.length;
            nextKeys.push(key);
            if (this._orderedKeys[idx] !== key) orderChanged = true;

            const existing = this._records.get(key);
            if (existing) {
                // Fast-path 1: exact JS string reference match (zero hashing!)
                if (existing.rawRef === entry.content) {
                    reusedFiles += 1;
                    continue;
                }
                // Fast-path 2: same length + same FNV-1a contentHash (e.g. re-serialized identical content)
                if (existing.rawLen === entry.content.length && existing.rawHash === contentHash(entry.content)) {
                    existing.rawRef = entry.content;
                    reusedFiles += 1;
                    continue;
                }
            }

            // File is new or modified -> parse & compile ONLY this file
            this._records.set(key, compileDocumentEntry(scope, entry.fileName, entry.content));
            reparsedFiles += 1;
        }

        // Prune deleted / out-of-scope files
        let removedFiles = 0;
        if (this._records.size !== seenKeys.size) {
            for (const oldKey of this._records.keys()) {
                if (!seenKeys.has(oldKey)) {
                    this._records.delete(oldKey);
                    removedFiles += 1;
                }
            }
        }
        if (nextKeys.length !== this._orderedKeys.length) orderChanged = true;

        // O(1) instant return when nothing changed at all!
        if (this._cachedSnapshot && reparsedFiles === 0 && removedFiles === 0 && !orderChanged) {
            return {
                ...this._cachedSnapshot,
                cacheStats: {
                    totalFiles: nextKeys.length,
                    reparsedFiles: 0,
                    reusedFiles,
                    removedFiles: 0,
                    unchangedHit: true,
                },
            };
        }

        this._orderedKeys = nextKeys;
        const compiledList = nextKeys.map(k => this._records.get(k)).filter(Boolean);
        this._cachedSnapshot = assembleCorpusFromCompiled(compiledList);

        return {
            ...this._cachedSnapshot,
            cacheStats: {
                totalFiles: nextKeys.length,
                reparsedFiles,
                reusedFiles,
                removedFiles,
                unchangedHit: false,
            },
        };
    }
}

function dedupeStrings(list) {
    const seen = new Set();
    const out = [];
    for (const item of list) {
        const clean = String(item ?? '').trim();
        if (!clean || clean.length < 2) continue;
        const key = clean.toLowerCase();
        if (seen.has(key)) continue;
        seen.add(key);
        out.push(clean);
    }
    return out;
}

/**
 * Precompile hook strings into lightweight stem descriptors + lazy Unicode RegExps:
 *  - Cold build of 1,200+ files creates ZERO RegExp objects up front (sub-20ms cold parse!).
 *  - Per-turn matching checks `lowerSceneText.includes(probePrefix)` FIRST in microseconds,
 *    compiling & running the Unicode word-boundary RegExp ONLY on the rare candidate that hits!
 */
export function compileHookMatchers(hooks = []) {
    if (!Array.isArray(hooks) || hooks.length === 0) return [];
    const compiled = [];
    for (const rawHook of hooks) {
        const hook = String(rawHook ?? '').trim().toLowerCase();
        if (hook.length < 2) continue;

        const words = hook.split(/\s+/).filter(Boolean);
        const canStem = words.every(w => w.length >= 4);
        const firstWord = words[0] || hook;
        const firstStemLen = canStem
            ? (firstWord.length >= 6 ? firstWord.length - 2 : firstWord.length - 1)
            : firstWord.length;
        const probePrefix = firstWord.slice(0, firstStemLen);

        compiled.push({
            rawHook,
            hook,
            words,
            canStem,
            probePrefix,
            exactRe: null,
            stemRe: null,
        });
    }
    return compiled;
}

function scoreCompiledHooks(compiledMatchers, lowerSceneText) {
    if (!lowerSceneText || !Array.isArray(compiledMatchers) || !compiledMatchers.length) {
        return { matched: false, score: 0, matchedHooks: [] };
    }
    const matchedHooks = [];
    let bestScore = 0;

    for (const m of compiledMatchers) {
        // Ultra-fast substring pre-filter: skips 99.9% of non-matching hooks in C++ `String.includes`!
        if (!lowerSceneText.includes(m.probePrefix)) continue;

        if (!m.exactRe) {
            m.exactRe = new RegExp(`(?:^|[^\\p{L}\\p{N}_])${escapeRegExp(m.hook)}(?:$|[^\\p{L}\\p{N}_])`, 'iu');
        }
        if (m.exactRe.test(lowerSceneText)) {
            matchedHooks.push(m.rawHook);
            bestScore = Math.max(bestScore, 1.0);
            continue;
        }
        if (m.canStem) {
            if (!m.stemRe) {
                const stemPattern = m.words
                    .map(w => {
                        const stemLen = w.length >= 6 ? w.length - 2 : w.length - 1;
                        return `${escapeRegExp(w.slice(0, stemLen))}[\\p{L}]{0,3}`;
                    })
                    .join('\\s+');
                m.stemRe = new RegExp(`(?:^|[^\\p{L}\\p{N}_])${stemPattern}(?:$|[^\\p{L}\\p{N}_])`, 'iu');
            }
            if (m.stemRe.test(lowerSceneText)) {
                matchedHooks.push(m.rawHook);
                bestScore = Math.max(bestScore, 0.88);
            }
        }
    }
    return {
        matched: matchedHooks.length > 0,
        score: bestScore,
        matchedHooks,
    };
}

/**
 * Match Unicode hooks against scene text.
 * Supports exact word/phrase match AND light Russian/Unicode inflection stemming
 * (e.g. hook `"Алиса"` matches `"Алису"`, `"Алисой"`, `"Алисе"`).
 */
export function scoreHookMatch(hooks, sceneText) {
    const hay = String(sceneText ?? '').toLowerCase();
    if (!hay || !Array.isArray(hooks) || !hooks.length) {
        return { matched: false, score: 0, matchedHooks: [] };
    }
    return scoreCompiledHooks(compileHookMatchers(hooks), hay);
}

function escapeRegExp(s) {
    return s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

/**
 * Incrementally sync embeddings for all blocks in the corpus.
 * Only blocks whose `contentHash` is missing from `vectorCache` (or built with a different model/dim)
 * are sent to the Embedding API. Stale entries can be pruned optionally.
 *
 * `vectorCache` structure:
 * `{ modelSignature: string, vectors: Record<contentHash, number[]> }`
 */
export async function syncCorpusEmbeddings({
    blocks,
    vectorCache,
    embeddingSlot,
    transport = {},
    batchSize = 32,
}) {
    const cache = vectorCache && typeof vectorCache === 'object'
        ? vectorCache
        : { modelSignature: '', vectors: {} };
    if (!cache.vectors || typeof cache.vectors !== 'object') cache.vectors = {};

    const sig = `${embeddingSlot?.protocol || 'openai_embeddings'}:${embeddingSlot?.model || ''}:${embeddingSlot?.dimensions || 'default'}`;
    if (cache.modelSignature && cache.modelSignature !== sig) {
        // Model or dimensionality changed — reset vector map cleanly
        cache.vectors = {};
    }
    cache.modelSignature = sig;

    const missingByHash = new Map();
    for (const block of blocks) {
        if (!Array.isArray(cache.vectors[block.hash]) || cache.vectors[block.hash].length === 0) {
            if (!missingByHash.has(block.hash)) {
                missingByHash.set(block.hash, block.embedText);
            }
        }
    }

    const entries = Array.from(missingByHash.entries());
    let embeddedCount = 0;

    for (let i = 0; i < entries.length; i += batchSize) {
        const slice = entries.slice(i, i + batchSize);
        const texts = slice.map(([, text]) => text);
        const vectors = await embedTexts({
            texts,
            taskType: 'RETRIEVAL_DOCUMENT',
            slotConfig: embeddingSlot,
            transport,
        });
        for (let j = 0; j < slice.length; j++) {
            const [hash] = slice[j];
            if (Array.isArray(vectors[j]) && vectors[j].length > 0) {
                cache.vectors[hash] = vectors[j];
                embeddedCount += 1;
            }
        }
    }

    return {
        vectorCache: cache,
        embeddedCount,
        cachedCount: blocks.length - missingByHash.size,
    };
}

/**
 * Run the full Hybrid Retrieval pipeline for the current RP turn:
 *   1. Extract scene window (last 3–5 messages).
 *   2. Fast Hook scan + Semantic Top-K search (using cached vectors + 1 query embedding).
 *   3. Expand 1-hop `[[wiki-links]]` (including split navigation index files!).
 *   4. Filter by cooldown.
 *   5. Conditional Gemini Decision-2 Gate (only called for ambiguous candidates!).
 *   6. Format winning blocks for clean ephemeral prompt injection & update cooldown state.
 */
export async function retrieveMemoriesForTurn({
    messages = [],
    rawFiles = [],
    corpus: prebuiltCorpus = null,
    corpusIndex = null,
    turnNumber = 1,
    hasHiddenHistory = false,
    cooldownMap = {},
    vectorCache = { modelSignature: '', vectors: {} },
    config = {},
    embeddingSlot = {},
    decisionSlot = {},
    transport = {},
}) {
    const cfg = { ...DEFAULT_RETRIEVAL_CONFIG, ...config };
    const startedAt = Date.now();
    const trace = {
        turnNumber,
        totalBlocks: 0,
        corpusCache: null,
        embeddedNewBlocks: 0,
        hookHits: [],
        semanticTopK: [],
        linkedCandidates: [],
        cooldownSkipped: [],
        autoApproved: [],
        decisionEvaluated: [],
        decisionCalled: false,
        injected: [],
        errors: [],
        latencyMs: 0,
    };

    const corpus = prebuiltCorpus
        ? prebuiltCorpus
        : corpusIndex
            ? corpusIndex.sync(rawFiles)
            : buildMemoryCorpus(rawFiles);
    trace.totalBlocks = corpus.blocks.length;
    trace.corpusCache = corpus.cacheStats || null;
    trace.anchorActive = false;
    const anchorText = (cfg.injectSceneAnchor !== false && (hasHiddenHistory || cfg.alwaysInjectAnchor))
        ? extractAnchorPromptText(corpus.anchors)
        : '';
    if (anchorText) trace.anchorActive = true;

    const windowMsgs = messages
        .filter(m => m && typeof m.text === 'string' && m.text.trim())
        .slice(-Math.max(1, Number(cfg.recentMessagesCount) || 4));

    const sceneText = windowMsgs
        .map(m => `${m.name || m.role || 'Speaker'}: ${m.text.trim()}`)
        .join('\n\n');

    if (!sceneText || corpus.blocks.length === 0) {
        trace.latencyMs = Date.now() - startedAt;
        const onlyAnchor = formatInjectedMemoriesPrompt([], undefined, anchorText);
        return { injectedBlocks: [], anchorText, promptText: onlyAnchor, vectorCache, cooldownMap, trace };
    }

    const candidateMap = new Map(); // uid -> candidate record

    // ---- Stage 1: Hook Matching (uses precompiled Unicode/Cyrillic matchers!) ----
    if (cfg.enableHooks) {
        const lowerScene = sceneText.toLowerCase();
        const hookMatches = [];
        for (const block of corpus.blocks) {
            const res = block.compiledHooks
                ? scoreCompiledHooks(block.compiledHooks, lowerScene)
                : scoreHookMatch(block.hooks, sceneText);
            if (res.matched) {
                hookMatches.push({ block, hookScore: res.score, matchedHooks: res.matchedHooks });
            }
        }
        // Also check navigation index files whose title/hooks match -> pull their linked targets!
        if (cfg.followWikiLinks) {
            for (const doc of corpus.documents) {
                if (doc.meta.archived || doc.meta.kind !== 'index') continue;
                const res = doc.compiledIndexHooks
                    ? scoreCompiledHooks(doc.compiledIndexHooks, lowerScene)
                    : scoreHookMatch(dedupeStrings([...doc.meta.hooks, doc.title]), sceneText);
                if (res.matched) {
                    for (const linkStem of doc.meta.links) {
                        const targets = corpus.byStem.get(linkStem.toLowerCase()) || [];
                        for (const t of targets) {
                            if (!t.isIndex && t.uid) {
                                upsertCandidate(candidateMap, t, {
                                    hookScore: 0.82,
                                    matchedHooks: res.matchedHooks,
                                    viaIndex: doc.fileName,
                                });
                            }
                        }
                    }
                }
            }
        }

        hookMatches
            .sort((a, b) => b.hookScore - a.hookScore)
            .slice(0, cfg.maxHookCandidates)
            .forEach(h => {
                trace.hookHits.push({ uid: h.block.uid, hooks: h.matchedHooks, score: h.hookScore });
                upsertCandidate(candidateMap, h.block, {
                    hookScore: h.hookScore,
                    matchedHooks: h.matchedHooks,
                });
            });
    }

    // ---- Stage 2: Incremental Embeddings + Semantic Top-K ----
    let queryVector = null;
    if (cfg.enableEmbeddings && embeddingSlot?.enabled !== false) {
        try {
            const syncRes = await syncCorpusEmbeddings({
                blocks: corpus.blocks,
                vectorCache,
                embeddingSlot,
                transport,
            });
            vectorCache = syncRes.vectorCache;
            trace.embeddedNewBlocks = syncRes.embeddedCount;

            const [qVec] = await embedTexts({
                texts: [sceneText],
                taskType: 'RETRIEVAL_QUERY',
                slotConfig: embeddingSlot,
                transport,
            });
            queryVector = qVec;

            if (Array.isArray(queryVector) && queryVector.length > 0) {
                const scored = [];
                for (const block of corpus.blocks) {
                    const bVec = vectorCache.vectors[block.hash];
                    if (!bVec) continue;
                    const sim = cosineSimilarity(queryVector, bVec);
                    if (sim >= cfg.minSemanticScore) {
                        scored.push({ block, semanticScore: sim });
                    }
                }
                scored.sort((a, b) => b.semanticScore - a.semanticScore);
                const topSlice = scored.slice(0, Math.max(1, Number(cfg.topK) || 5));
                for (const item of topSlice) {
                    trace.semanticTopK.push({
                        uid: item.block.uid,
                        score: Number(item.semanticScore.toFixed(4)),
                    });
                    upsertCandidate(candidateMap, item.block, {
                        semanticScore: item.semanticScore,
                    });
                }
            }
        } catch (err) {
            trace.errors.push(`embeddings: ${err?.message || err}`);
        }
    }

    // ---- Stage 3: 1-Hop [[wiki-link]] Expansion ----
    if (cfg.followWikiLinks && candidateMap.size > 0) {
        const seedCandidates = Array.from(candidateMap.values());
        for (const cand of seedCandidates) {
            for (const linkStem of cand.block.links || []) {
                const linkedItems = corpus.byStem.get(linkStem.toLowerCase()) || [];
                for (const linked of linkedItems) {
                    if (linked.isIndex || !linked.uid || candidateMap.has(linked.uid)) continue;
                    let linkSem = 0;
                    if (queryVector && vectorCache.vectors?.[linked.hash]) {
                        linkSem = cosineSimilarity(queryVector, vectorCache.vectors[linked.hash]);
                    }
                    // Include linked block if semantically plausible or parent had strong hook/semantic hit
                    if (linkSem >= cfg.minSemanticScore * 0.85 || cand.combinedScore >= 0.75) {
                        trace.linkedCandidates.push({ uid: linked.uid, from: cand.block.uid });
                        upsertCandidate(candidateMap, linked, {
                            semanticScore: linkSem,
                            linkedFrom: cand.block.uid,
                        });
                    }
                }
            }
        }
    }

    // ---- Stage 4: Cooldown Filter ----
    const postCooldown = [];
    for (const cand of candidateMap.values()) {
        const lastTurn = cooldownMap?.[cand.block.uid];
        if (
            typeof lastTurn === 'number' &&
            cfg.cooldownTurns > 0 &&
            turnNumber - lastTurn >= 0 &&
            turnNumber - lastTurn <= cfg.cooldownTurns &&
            cand.semanticScore < cfg.cooldownOverrideScore
        ) {
            trace.cooldownSkipped.push({ uid: cand.block.uid, lastTurn });
            continue;
        }
        postCooldown.push(cand);
    }

    // ---- Stage 5: Conditional Gemini Decision-2 Gate ----
    const approved = [];
    const ambiguous = [];

    for (const cand of postCooldown) {
        const autoBySemantic = cand.semanticScore >= cfg.autoInjectSemanticScore;
        const autoByHook = cfg.autoInjectExactHook && cand.hookScore >= 1.0;

        if (!cfg.enableDecisionGate || decisionSlot?.enabled === false) {
            approved.push({ ...cand, finalScore: cand.combinedScore, reason: 'no-decision-gate' });
        } else if (autoBySemantic || autoByHook) {
            trace.autoApproved.push({ uid: cand.block.uid, score: cand.combinedScore });
            approved.push({ ...cand, finalScore: Math.max(cand.combinedScore, 0.95), reason: 'auto-confident' });
        } else {
            ambiguous.push(cand);
        }
    }

    if (ambiguous.length > 0 && cfg.enableDecisionGate && decisionSlot?.enabled !== false) {
        try {
            trace.decisionCalled = true;
            const candidateCatalog = ambiguous
                .map((c, idx) => `[M${idx}] (${c.block.scope}/${c.block.fileName} — ${c.block.docTitle}): ${c.block.text}`)
                .join('\n\n');

            const sharedInput = `CURRENT ROLEPLAY SCENE (most recent messages):\n${sceneText}\n\nCANDIDATE MEMORIES:\n${candidateCatalog}`;

            const questions = ambiguous.map((c, idx) => ({
                name: `m_${idx}`,
                type: 'yesno',
                instructions: `Is candidate memory [M${idx}] ("${summarizeBlock(c.block, c.block.docTitle, 140)}") relevant, useful, or emotionally/factually triggered so that the character or narrator should have it in mind for the very next response in this scene?`,
                trueDescription: 'Directly or implicitly relevant to the action, setting, dialogue, character traits/trauma, items, or relationships in the current scene.',
                falseDescription: 'Unrelated background trivia or an event that has no bearing on the current moment.',
            }));

            const decisionRes = await evaluateDecisions({
                input: sharedInput,
                questions,
                slotConfig: decisionSlot,
                transport,
            });

            ambiguous.forEach((cand, idx) => {
                const ans = decisionRes.answers[`m_${idx}`];
                const prob = ans?.probability ?? 0;
                trace.decisionEvaluated.push({
                    uid: cand.block.uid,
                    probability: Number(prob.toFixed(4)),
                    passed: prob >= cfg.decisionThreshold,
                });
                if (prob >= cfg.decisionThreshold) {
                    approved.push({
                        ...cand,
                        decisionProbability: prob,
                        finalScore: prob,
                        reason: 'decision-gate',
                    });
                }
            });
        } catch (err) {
            trace.errors.push(`decision: ${err?.message || err}`);
            // Graceful degradation: fall back to combined hook/semantic score if Decision endpoint errors
            for (const cand of ambiguous) {
                if (cand.combinedScore >= 0.55) {
                    approved.push({ ...cand, finalScore: cand.combinedScore, reason: 'decision-error-fallback' });
                }
            }
        }
    }

    // ---- Stage 6: Rank, Budget Cap, Format & Cooldown Update ----
    approved.sort((a, b) => b.finalScore - a.finalScore);

    const injectedBlocks = [];
    let usedChars = 0;
    const nextCooldownMap = { ...(cooldownMap || {}) };

    for (const item of approved) {
        if (injectedBlocks.length >= cfg.maxInjectedBlocks) break;
        const blockLen = item.block.text.length + item.block.docTitle.length + 20;
        if (injectedBlocks.length > 0 && usedChars + blockLen > cfg.maxInjectedChars) continue;

        injectedBlocks.push({
            uid: item.block.uid,
            scope: item.block.scope,
            fileName: item.block.fileName,
            docTitle: item.block.docTitle,
            id: item.block.id,
            text: item.block.text,
            score: Number(item.finalScore.toFixed(4)),
            reason: item.reason,
        });
        usedChars += blockLen;
        nextCooldownMap[item.block.uid] = turnNumber;
    }

    trace.injected = injectedBlocks.map(b => ({ uid: b.uid, score: b.score, reason: b.reason }));
    trace.latencyMs = Date.now() - startedAt;

    const promptText = formatInjectedMemoriesPrompt(injectedBlocks, undefined, anchorText);

    return {
        injectedBlocks,
        anchorText,
        promptText,
        vectorCache,
        cooldownMap: nextCooldownMap,
        trace,
    };
}

function upsertCandidate(map, block, patch) {
    const existing = map.get(block.uid) || {
        block,
        hookScore: 0,
        semanticScore: 0,
        matchedHooks: [],
        linkedFrom: null,
        viaIndex: null,
        combinedScore: 0,
    };
    if (patch.hookScore !== undefined) existing.hookScore = Math.max(existing.hookScore, patch.hookScore);
    if (patch.semanticScore !== undefined) existing.semanticScore = Math.max(existing.semanticScore, patch.semanticScore);
    if (patch.matchedHooks?.length) {
        existing.matchedHooks = dedupeStrings([...existing.matchedHooks, ...patch.matchedHooks]);
    }
    if (patch.linkedFrom && !existing.linkedFrom) existing.linkedFrom = patch.linkedFrom;
    if (patch.viaIndex && !existing.viaIndex) existing.viaIndex = patch.viaIndex;

    existing.combinedScore = Math.max(
        existing.hookScore,
        existing.semanticScore,
        existing.hookScore > 0 && existing.semanticScore > 0
            ? Math.min(1, existing.semanticScore + 0.2 * existing.hookScore)
            : 0,
    );
    map.set(block.uid, existing);
}

function extractAnchorPromptText(anchors = []) {
    if (!Array.isArray(anchors) || anchors.length === 0) return '';
    // Prefer chat-scoped anchor over character-scoped anchor
    const chosen = anchors.find(a => a.scope === 'chat') || anchors[0];
    const lines = (chosen?.doc?.blocks || []).map(b => b.text.trim()).filter(Boolean);
    return lines.join('\n').slice(0, 1200);
}

/**
 * Format winning blocks (plus optional compact scene-continuity anchor when older messages were hidden)
 * into a clean, zero-noise context note for the main RP model.
 */
export function formatInjectedMemoriesPrompt(
    injectedBlocks = [],
    header = '[Recalled Long-Term Memories — relevant to the current scene]',
    anchorText = '',
) {
    const sections = [];

    if (anchorText) {
        sections.push(`[Current Story & Scene Continuity Anchor]\n${anchorText.trim()}`);
    }

    if (Array.isArray(injectedBlocks) && injectedBlocks.length > 0) {
        const byDoc = new Map();
        for (const item of injectedBlocks) {
            const key = `${item.scope}:${item.fileName}`;
            if (!byDoc.has(key)) {
                byDoc.set(key, { title: item.docTitle || item.fileName, items: [] });
            }
            byDoc.get(key).items.push(item.text.trim());
        }

        const docSections = [];
        for (const group of byDoc.values()) {
            docSections.push(`### ${group.title}\n${group.items.map(t => `- ${t.replace(/\n+/g, '\n  ')}`).join('\n')}`);
        }
        sections.push(`${header}\n${docSections.join('\n\n')}`);
    }

    return sections.join('\n\n');
}
