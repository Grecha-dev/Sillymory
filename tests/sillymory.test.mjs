import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { test } from 'node:test';

import {
    extractWikiLinks,
    normalizeMarkdownText,
    parseMarkdownDocument,
    sanitizeFileName,
    serializeMarkdownDocument,
} from '../src/markdownBlocks.js';
import {
    cosineSimilarity,
    embedTexts,
    evaluateDecisions,
    fetchAvailableModels,
    generateArchivistText,
} from '../src/apiClients.js';
import {
    buildMemoryCorpus,
    IncrementalCorpusIndex,
    retrieveMemoriesForTurn,
    scoreHookMatch,
} from '../src/retrievalEngine.js';
import {
    applyMemoryOperations,
    runMemoryCurator,
    undoMemoryTransaction,
} from '../src/memoryOperations.js';
import { HybridMemoryStore } from '../src/storageAdapter.js';
import {
    executeAutoHide,
    measureChatContext,
    rollbackAutoHide,
} from '../src/contextAutoHide.js';
import { init as initServerPlugin } from '../server-plugin/index.mjs';
import {
    getActiveMaxContextTokens,
    resolveTavernProfileConnection,
    runPreGenerationRecall,
    triggerBackgroundCurator,
    handleUndoLastOperation,
} from '../index.js';

// Deterministic semantic vector generator for realistic offline tests
function semanticMockVector(text) {
    const t = String(text || '').toLowerCase();
    // 6 orthogonal semantic axes: [water/drowning, childhood, relationships/romance, combat/sword, tavern/inn, magic]
    const axes = [
        /(озер|вод|утон|пирс|плава|глубок|lake|water|drown|pier|swim)/i.test(t) ? 1 : 0,
        /(детств|ребёнк|маленьк|школ|childhood)/i.test(t) ? 0.6 : 0,
        /(люб|отношен|поцел|ревн|довер|relationship)/i.test(t) ? 1 : 0,
        /(меч|клин|бой|шрам|оружи|sword)/i.test(t) ? 1 : 0,
        /(таверн|трактир|комнат|эль|tavern)/i.test(t) ? 1 : 0,
        /(маги|руна|заклин|артефакт|magic)/i.test(t) ? 1 : 0,
    ];
    // Add tiny deterministic hash noise so non-matching items aren't zero-norm
    axes.push(0.05, ((t.length % 7) + 1) * 0.01);
    return axes;
}

// Minimal Express-compatible in-memory router harness to test the real server plugin routes!
function createMockExpressRouter() {
    const routes = new Map();
    const router = {
        get: (p, fn) => routes.set(`GET ${p}`, fn),
        post: (p, fn) => routes.set(`POST ${p}`, fn),
    };
    const dispatch = async (url, init = {}) => {
        const method = (init.method || 'GET').toUpperCase();
        const routePath = url.replace(/^\/api\/plugins\/sillymory/, '');
        const handler = routes.get(`${method} ${routePath}`);
        if (!handler) {
            return new Response(JSON.stringify({ ok: false, error: 'Not found' }), { status: 404 });
        }
        const body = init.body ? JSON.parse(init.body) : {};
        let statusCode = 200;
        let payload = null;
        const res = {
            status(code) { statusCode = code; return this; },
            json(obj) { payload = obj; return this; },
        };
        await handler({ body, headers: init.headers || {} }, res);
        return new Response(JSON.stringify(payload), {
            status: statusCode,
            headers: { 'Content-Type': 'application/json' },
        });
    };
    return { router, dispatch };
}

test('1. Markdown block parser preserves human paragraphs, assigns stable IDs, parses frontmatter & [[wiki-links]]', () => {
    const raw = `# Алиса

В детстве Алиса едва не утонула в озере, с тех пор боится глубокой воды. Связано с [[harbor_incident]].

Любит горячий яблочный сидр и терпеть не может ложь.`;

    const normalized = normalizeMarkdownText(raw, 'alice.md');
    const doc1 = parseMarkdownDocument(normalized, 'alice.md');
    assert.equal(doc1.title, 'Алиса');
    assert.equal(doc1.blocks.length, 2);
    assert.deepEqual(doc1.meta.links, ['harbor_incident']);
    assert.deepEqual(extractWikiLinks(doc1.blocks[0].text), ['harbor_incident']);

    // Re-serializing and re-parsing must preserve exact block IDs and text byte-for-byte
    const roundTrip = parseMarkdownDocument(serializeMarkdownDocument(doc1), 'alice.md');
    assert.deepEqual(roundTrip.blocks.map(b => b.id), doc1.blocks.map(b => b.id));
    assert.deepEqual(roundTrip.blocks.map(b => b.text), doc1.blocks.map(b => b.text));
    assert.equal(sanitizeFileName('../evil/path/Моя Память'), 'Моя Память.md');
});

test('2. Multi-protocol API clients support OpenAI Decisions (/v1/decisions), Google Native (/v1beta/decisions), and both Embedding formats', async () => {
    const calls = [];
    const mockFetch = async (url, init) => {
        const body = JSON.parse(init.body);
        calls.push({ url, headers: init.headers, body });

        if (url.endsWith('/v1/decisions')) {
            assert.equal(body.questions[0].type, 'predicate');
            assert.equal(body.questions[1].type, 'choice');
            return new Response(JSON.stringify({
                model: 'gemini-decision-2',
                answers: [
                    { type: 'predicate', name: 'q_rel', probability: 0.91 },
                    { type: 'choice', name: 'q_act', choice: 'SPLIT', confidence: 0.84, probabilities: [{ value: 'SKIP', probability: 0.16 }, { value: 'SPLIT', probability: 0.84 }] },
                ],
            }), { status: 200 });
        }

        if (url.endsWith('/v1beta/decisions')) {
            assert.equal(body.questions.q_rel.type, 'noul');
            assert.equal(init.headers['x-goog-api-key'], 'goog-secret');
            return new Response(JSON.stringify({
                answers: {
                    q_rel: { noul: 0.77, confidence: 0.77 },
                    q_act: { choice: 'UPDATE', confidence: 0.72, probabilities: { SKIP: 0.28, UPDATE: 0.72 } },
                },
            }), { status: 200 });
        }

        if (url.endsWith('/v1/embeddings')) {
            return new Response(JSON.stringify({
                data: body.input.map((_, index) => ({ index, embedding: [3, 4] })),
            }), { status: 200 });
        }

        if (url.includes(':batchEmbedContents')) {
            return new Response(JSON.stringify({
                embeddings: body.requests.map(() => ({ values: [0, 5] })),
            }), { status: 200 });
        }

        throw new Error(`Unexpected URL: ${url}`);
    };

    const questions = [
        { name: 'q_rel', type: 'yesno', instructions: 'Is memory relevant?' },
        { name: 'q_act', type: 'choice', instructions: 'Pick action', options: { SKIP: 'No change', SPLIT: 'Split file', UPDATE: 'Update file' } },
    ];

    // OpenAI-compatible Decisions
    const oaiDec = await evaluateDecisions({
        input: 'Scene text',
        questions,
        slotConfig: { protocol: 'openai_decisions', baseUrl: 'http://proxy.local/v1', model: 'gemini-decision-2', apiKey: 'sk-proxy' },
        transport: { fetchImpl: mockFetch },
    });
    assert.equal(oaiDec.answers.q_rel.probability, 0.91);
    assert.equal(oaiDec.answers.q_act.choice, 'SPLIT');

    // Google Native Decisions
    const googDec = await evaluateDecisions({
        input: 'Scene text',
        questions,
        slotConfig: { protocol: 'google_decisions', baseUrl: 'https://generativelanguage.googleapis.com', model: 'gemini-decision-2', apiKey: 'goog-secret' },
        transport: { fetchImpl: mockFetch },
    });
    assert.equal(googDec.answers.q_rel.probability, 0.77);
    assert.equal(googDec.answers.q_act.choice, 'UPDATE');

    // OpenAI + Google Embeddings (L2 normalized)
    const oaiEmb = await embedTexts({
        texts: ['hello'],
        slotConfig: { protocol: 'openai_embeddings', baseUrl: 'http://proxy.local/v1', model: 'gemini-embedding-2', dimensions: 768 },
        transport: { fetchImpl: mockFetch },
    });
    assert.ok(Math.abs(oaiEmb[0][0] - 0.6) < 1e-6 && Math.abs(oaiEmb[0][1] - 0.8) < 1e-6);

    const googEmb = await embedTexts({
        texts: ['a', 'b'],
        slotConfig: { protocol: 'google_embeddings', baseUrl: 'https://generativelanguage.googleapis.com', model: 'gemini-embedding-2', apiKey: 'goog-secret' },
        transport: { fetchImpl: mockFetch },
    });
    assert.equal(googEmb.length, 2);
    assert.equal(cosineSimilarity(googEmb[0], googEmb[1]), 1);
});

test('3. Hybrid Retrieval: catches keyword-less pier/lake trauma via Embeddings + Decision-2, caches vectors, and enforces Cooldown', async () => {
    // Russian inflection hook check ("Алиса" matches "Алису", "Алисой")
    assert.equal(scoreHookMatch(['Алиса'], 'Он позвал Алису на прогулку.').matched, true);
    assert.equal(scoreHookMatch(['Алиса'], 'Пустая таверна ночью.').matched, false);

    const rawFiles = [
        {
            scope: 'chat',
            fileName: 'fears.md',
            content: normalizeMarkdownText(
                `---\ntitle: Страхи героини\nhooks: []\n---\n# Страхи героини\n\nВ детстве она едва не утонула в озере, с тех пор панически боится глубокой воды.\n\nТерпеть не может пауков на чердаках.`,
                'fears.md',
            ),
        },
        {
            scope: 'character',
            fileName: 'gear.md',
            content: normalizeMarkdownText(
                `---\ntitle: Снаряжение\nhooks: [Моргенштерн]\n---\n# Снаряжение\n\nКлинок Моргенштерн выкован из метеоритного железа.`,
                'gear.md',
            ),
        },
    ];

    let embedApiCalls = 0;
    let embeddedTextsTotal = 0;
    let decisionCalls = 0;

    const mockFetch = async (url, init) => {
        const body = JSON.parse(init.body);
        if (url.endsWith('/embeddings')) {
            embedApiCalls += 1;
            embeddedTextsTotal += body.input.length;
            return new Response(JSON.stringify({
                data: body.input.map((t, index) => ({ index, embedding: semanticMockVector(t) })),
            }), { status: 200 });
        }
        if (url.endsWith('/decisions')) {
            decisionCalls += 1;
            const answers = body.questions.map(q => ({
                type: 'predicate',
                name: q.name,
                // Approve only the drowning trauma, reject spiders/irrelevant items!
                probability: /утонула|глубокой воды/i.test(q.instructions) ? 0.94 : 0.12,
            }));
            return new Response(JSON.stringify({ answers }), { status: 200 });
        }
        throw new Error(`Unexpected URL: ${url}`);
    };

    const messages = [
        { name: 'User', text: 'Он улыбнулся, подошёл к краю деревянного пирса и предложил ей спрыгнуть вниз и поплавать вместе.' },
    ];

    const slotCfg = { baseUrl: 'http://proxy.local/v1' };

    // Turn 1: NO keywords ("Алиса", "озеро", "утонула" are all absent from user message!),
    // Embedding catches semantic proximity (пирс/поплавать <-> озеро/глубокая вода), Decision-2 approves ONLY water trauma!
    const turn1 = await retrieveMemoriesForTurn({
        messages,
        rawFiles,
        turnNumber: 1,
        cooldownMap: {},
        vectorCache: { modelSignature: '', vectors: {} },
        config: { autoInjectSemanticScore: 0.99, cooldownTurns: 3 },
        embeddingSlot: { ...slotCfg, protocol: 'openai_embeddings', model: 'gemini-embedding-2' },
        decisionSlot: { ...slotCfg, protocol: 'openai_decisions', model: 'gemini-decision-2' },
        transport: { fetchImpl: mockFetch },
    });

    assert.equal(turn1.injectedBlocks.length, 1);
    assert.match(turn1.injectedBlocks[0].text, /утонула в озере/);
    assert.ok(!/пауков/.test(turn1.promptText));
    assert.equal(turn1.trace.embeddedNewBlocks, 3); // 3 blocks indexed initially
    assert.equal(decisionCalls, 1);

    // Turn 2 (immediately next turn with same scene):
    //   1) Unchanged blocks MUST NOT be re-embedded (`embeddedNewBlocks === 0`, only 1 query text embedded!)
    //   2) Water trauma block is on COOLDOWN, so it is NOT spammed again AND Decision is skipped cleanly!
    const prevEmbedTotal = embeddedTextsTotal;
    const turn2 = await retrieveMemoriesForTurn({
        messages,
        rawFiles,
        turnNumber: 2,
        cooldownMap: turn1.cooldownMap,
        vectorCache: turn1.vectorCache,
        config: { autoInjectSemanticScore: 0.99, cooldownTurns: 3, cooldownOverrideScore: 1.01 },
        embeddingSlot: { ...slotCfg, protocol: 'openai_embeddings', model: 'gemini-embedding-2' },
        decisionSlot: { ...slotCfg, protocol: 'openai_decisions', model: 'gemini-decision-2' },
        transport: { fetchImpl: mockFetch },
    });

    assert.equal(turn2.trace.embeddedNewBlocks, 0);
    assert.equal(embeddedTextsTotal - prevEmbedTotal, 1); // Only the 1 scene query was embedded!
    assert.equal(turn2.injectedBlocks.length, 0);
    assert.equal(turn2.trace.cooldownSkipped.length, 1);
    assert.equal(decisionCalls, 1); // Conditional Decision was NOT called when all candidates cooled down!
});

test('4. Structural Operations: SPLIT preserves 100% original text & block IDs, builds [[wiki-link]] index, blocks MERGE↔SPLIT loops, and supports atomic Undo', () => {
    const originalBlocks = [
        'В 7 лет Алиса нашла старые карманные часы деда на чердаке.',
        'Отношения с братом Марком испортились после пожара в поместье.',
        'В 9 лет едва не утонула в ледяном озере у старой мельницы.',
        'Тайно влюблена в капитана стражи, но скрывает это за сарказмом.',
        'Боится замкнутых тёмных подвалов без факела.',
        'После падения с лошади в детстве остался маленький шрам над бровью.',
    ];
    const aliceMd = normalizeMarkdownText(
        `---\ntitle: Алиса\nhooks: [Алиса]\n---\n# Алиса\n\n${originalBlocks.join('\n\n')}`,
        'alice.md',
    );
    const parsedBefore = parseMarkdownDocument(aliceMd, 'alice.md');
    assert.equal(parsedBefore.blocks.length, 6);

    // 4a. Integrity check: Omitting block #6 during SPLIT MUST be rejected without corrupting alice.md!
    const badSplit = applyMemoryOperations({
        operations: [{
            action: 'SPLIT',
            source: 'alice.md',
            targets: [
                { file: 'alice_childhood.md', blocks: [1, 6] },
                { file: 'alice_relationships.md', blocks: [2, 4] },
                // blocks 3 and 5 missing!
            ],
        }],
        filesMap: { 'alice.md': aliceMd },
        turnNumber: 10,
    });
    assert.equal(badSplit.rejected.length, 1);
    assert.match(badSplit.rejected[0].reason, /integrity violation/);
    assert.equal(badSplit.filesMap['alice.md'], aliceMd);

    // 4b. Valid SPLIT across 3 topic files using 1-based block numbers
    const goodSplit = applyMemoryOperations({
        operations: [{
            action: 'SPLIT',
            source: 'alice.md',
            targets: [
                { file: 'alice_childhood.md', title: 'Алиса — Детство', blocks: [1, 6] },
                { file: 'alice_relationships.md', title: 'Алиса — Отношения', blocks: [2, 4] },
                { file: 'alice_fears.md', title: 'Алиса — Страхи', blocks: [3, 5] },
            ],
        }],
        filesMap: { 'alice.md': aliceMd },
        turnNumber: 10,
    });

    assert.equal(goodSplit.rejected.length, 0);
    assert.equal(goodSplit.applied[0].action, 'SPLIT');

    // Source file turned into an Obsidian navigation index with [[wiki-links]]!
    const navDoc = parseMarkdownDocument(goodSplit.filesMap['alice.md'], 'alice.md');
    assert.equal(navDoc.meta.kind, 'index');
    assert.deepEqual(navDoc.meta.links, ['alice_childhood', 'alice_relationships', 'alice_fears']);
    assert.match(goodSplit.filesMap['alice.md'], /\[\[alice_childhood\]\]/);
    assert.match(goodSplit.filesMap['alice.md'], /\[\[alice_fears\]\]/);

    // Every single original block text AND original block ID survived byte-for-byte!
    const childCorpus = buildMemoryCorpus(
        Object.entries(goodSplit.filesMap).map(([fileName, content]) => ({ scope: 'chat', fileName, content })),
    );
    assert.equal(childCorpus.blocks.length, 6);
    assert.deepEqual(
        new Set(childCorpus.blocks.map(b => b.text)),
        new Set(originalBlocks),
    );
    assert.deepEqual(
        new Set(childCorpus.blocks.map(b => b.id)),
        new Set(parsedBefore.blocks.map(b => b.id)),
    );

    // 4c. Cycle protection: attempting to immediately MERGE those 3 split files back on turn 12 MUST be blocked!
    const loopAttempt = applyMemoryOperations({
        operations: [{
            action: 'MERGE',
            sources: ['alice_childhood.md', 'alice_relationships.md', 'alice_fears.md'],
            target: 'alice_merged.md',
        }],
        filesMap: goodSplit.filesMap,
        turnNumber: 12,
        guardState: goodSplit.guardState,
    });
    assert.equal(loopAttempt.rejected.length, 1);
    assert.match(loopAttempt.rejected[0].reason, /cycle guard|cooldown guard/i);

    // 4d. Atomic Undo restores exact single-file state and deletes the 3 created subfiles!
    const undone = undoMemoryTransaction({
        transaction: goodSplit.transaction,
        filesMap: goodSplit.filesMap,
    });
    assert.deepEqual(Object.keys(undone.filesMap), ['alice.md']);
    assert.equal(undone.filesMap['alice.md'], aliceMd);
});

test('5. Remaining operations (CREATE, UPDATE, MOVE, LINK, ARCHIVE, MERGE after lock expiry) work cleanly', () => {
    let state = { filesMap: {}, guardState: {} };

    state = applyMemoryOperations({
        operations: [
            { action: 'CREATE', file: 'tavern.md', title: 'Таверна', hooks: ['Грифон'], blocks: ['Хозяин таверны должен герою 50 золотых.', 'В подвале спрятан тайный ход.'] },
            { action: 'CREATE', file: 'quest.md', title: 'Квест', blocks: ['Найти пропавший ключ бургомистра.'] },
            { action: 'LINK', source: 'tavern.md', targets: ['quest.md'], bidirectional: true },
        ],
        filesMap: state.filesMap,
        turnNumber: 1,
    });
    assert.deepEqual(parseMarkdownDocument(state.filesMap['tavern.md'], 'tavern.md').meta.links, ['quest']);
    assert.deepEqual(parseMarkdownDocument(state.filesMap['quest.md'], 'quest.md').meta.links, ['tavern']);

    // MOVE block #2 from tavern.md to secret_passages.md
    state = applyMemoryOperations({
        operations: [{ action: 'MOVE', source: 'tavern.md', target: 'secret_passages.md', blocks: [2] }],
        filesMap: state.filesMap,
        turnNumber: 2,
    });
    assert.equal(parseMarkdownDocument(state.filesMap['tavern.md'], 'tavern.md').blocks.length, 1);
    assert.match(state.filesMap['secret_passages.md'], /В подвале спрятан тайный ход/);

    // MERGE quest.md + secret_passages.md into plot.md
    state = applyMemoryOperations({
        operations: [{ action: 'MERGE', sources: ['quest.md', 'secret_passages.md'], target: 'plot.md', title: 'Сюжет' }],
        filesMap: state.filesMap,
        turnNumber: 3,
    });
    assert.equal(state.filesMap['quest.md'], undefined);
    assert.equal(state.filesMap['secret_passages.md'], undefined);
    assert.equal(parseMarkdownDocument(state.filesMap['plot.md'], 'plot.md').blocks.length, 2);

    // ARCHIVE plot.md removes it from active retrieval corpus without deleting file
    state = applyMemoryOperations({
        operations: [{ action: 'ARCHIVE', file: 'plot.md' }],
        filesMap: state.filesMap,
        turnNumber: 4,
    });
    const corpus = buildMemoryCorpus(
        Object.entries(state.filesMap).map(([fileName, content]) => ({ scope: 'chat', fileName, content })),
    );
    assert.equal(corpus.blocks.length, 1); // Only tavern.md remains active
    assert.ok(state.filesMap['plot.md']); // Archived file still safely exists on disk
});

test('6. End-to-End SillyTavern integration with real Disk Server Plugin, Proxy, Pre-Gen Interceptor, Curator & Undo', async () => {
    const tmpVault = fs.mkdtempSync(path.join(os.tmpdir(), 'sillymory-vault-'));
    try {
        // Upstream AI proxy mock (OpenAI-compatible Decisions + Embeddings + Chat Completions)
        const upstreamFetch = async (url, init) => {
            const body = JSON.parse(init.body);
            if (url.endsWith('/v1/decisions')) {
                const answers = body.questions.map(q => ({
                    type: 'predicate',
                    name: q.name,
                    probability: q.name === 'q_already_known' ? 0.08 : 0.88,
                }));
                return new Response(JSON.stringify({ answers }), { status: 200 });
            }
            if (url.endsWith('/v1/embeddings')) {
                return new Response(JSON.stringify({
                    data: body.input.map((t, index) => ({ index, embedding: semanticMockVector(t) })),
                }), { status: 200 });
            }
            if (url.endsWith('/v1/chat/completions')) {
                const plan = {
                    operations: [
                        {
                            action: 'CREATE',
                            file: 'alice_lake.md',
                            title: 'Травма Алисы',
                            hooks: ['Алиса'],
                            blocks: [
                                {
                                    text: 'В детстве Алиса едва не утонула в глубоком озере и с тех пор боится глубокой воды.',
                                    hooks: ['озеро'],
                                },
                            ],
                        },
                    ],
                };
                return new Response(JSON.stringify({
                    choices: [{ message: { content: JSON.stringify(plan) } }],
                }), { status: 200 });
            }
            throw new Error(`Unexpected upstream URL: ${url}`);
        };

        // Boot the real Sillymory server plugin against tmpVault!
        const { router, dispatch } = createMockExpressRouter();
        await initServerPlugin(router, { storageRoot: tmpVault, fetchImpl: upstreamFetch });

        // Mock global fetch & SillyTavern runtime context
        let injectedPrompt = '';
        const mockTavernContext = {
            extensionSettings: {},
            chatMetadata: {},
            chatId: 'alice_rp_chat_01',
            characterId: 0,
            characters: [{ name: 'Алиса', avatar: 'alice.png', description: 'Рыжеволосая путешественница.' }],
            chat: [
                { is_user: false, name: 'Алиса', mes: 'Я никогда никому не рассказывала, но в детстве я чуть не утонула в озере и до дрожи боюсь глубокой воды.' },
            ],
            extension_prompt_types: { IN_CHAT: 1 },
            setExtensionPrompt(_key, val) { injectedPrompt = val; },
            saveSettingsDebounced() {},
            saveMetadataDebounced() {},
            getRequestHeaders: () => ({ 'Content-Type': 'application/json' }),
        };

        const originalFetch = globalThis.fetch;
        globalThis.SillyTavern = { getContext: () => mockTavernContext };
        globalThis.fetch = async (url, init) => {
            if (String(url).startsWith('/api/plugins/sillymory')) {
                return dispatch(String(url), init);
            }
            return upstreamFetch(url, init);
        };

        try {
            // Step A: Run background curator -> creates real `alice_lake.md` on disk via server plugin!
            const curateRes = await triggerBackgroundCurator({ forceRun: true });
            assert.equal(curateRes.applied[0].action, 'CREATE');

            const diskFile = path.join(tmpVault, 'chats', 'alice_rp_chat_01', 'alice_lake.md');
            assert.equal(fs.existsSync(diskFile), true);
            assert.match(fs.readFileSync(diskFile, 'utf8'), /утонула в глубоком озере/);

            // Step B: Fast-forward dialogue (keyword-less pier scene) and invoke SillyTavern's `sillymory_generateInterceptor`!
            mockTavernContext.chat.push({
                is_user: true,
                name: 'Игрок',
                mes: 'Пошли на край пирса, спрыгнем вниз и поплаваем наперегонки!',
            });

            await globalThis.sillymory_generateInterceptor(mockTavernContext.chat, 8192, () => {}, 'normal');
            assert.match(injectedPrompt, /Recalled Long-Term Memories/);
            assert.match(injectedPrompt, /боится глубокой воды/);

            // Step C: Verify browser-fallback HybridMemoryStore also works seamlessly when plugin is offline
            const browserBag = {};
            const fallbackStore = new HybridMemoryStore({
                fetchImpl: async () => new Response('Not Found', { status: 404 }),
                getBrowserBag: (_scope, id) => (browserBag[id] ||= {}),
            });
            assert.equal(await fallbackStore.probePlugin(), false);
            await fallbackStore.applyFileChanges('chat', 'offline_chat', {
                changedFiles: [{ fileName: 'note.md', content: '# Note\n\nOffline memory works.' }],
            });
            const loadedOffline = await fallbackStore.loadAllFiles('chat', 'offline_chat');
            assert.equal(loadedOffline.mode, 'browser');
            assert.match(loadedOffline.filesMap['note.md'], /Offline memory works/);

            // Step D: Test 1-click Undo on the disk vault -> removes created file cleanly!
            const undoOk = await handleUndoLastOperation('chat');
            assert.equal(undoOk, true);
            assert.equal(fs.existsSync(diskFile), false);
        } finally {
            globalThis.fetch = originalFetch;
            delete globalThis.SillyTavern;
        }
    } finally {
        fs.rmSync(tmpVault, { recursive: true, force: true });
    }
});

test('7. 5-Detector Decision-2 Importance Radar: duplicate suppression, state-shift override & _story_state.md anchor', async () => {
    // 7a. Duplicate suppression: if character merely repeats a fact already in card/active memories, Archivist is NOT called!
    let archivistCalls = 0;
    const dupTransport = {
        fetchImpl: async (url, init) => {
            const body = JSON.parse(init.body);
            if (url.endsWith('/v1/decisions')) {
                // Verify card info and active recalled memories were included in Decision-2 radar context!
                assert.match(body.input, /KNOWN CARD INFO:/);
                assert.match(body.input, /ACTIVE SCENE MEMORIES:/);
                assert.equal(body.questions.some(q => q.name === 'q_plot_event'), true);
                assert.equal(body.questions.some(q => q.name === 'q_char_reveal'), true);
                assert.equal(body.questions.some(q => q.name === 'q_state_shift'), true);
                assert.equal(body.questions.some(q => q.name === 'q_scene_ended'), true);
                assert.equal(body.questions.some(q => q.name === 'q_already_known'), true);

                const probs = {
                    q_plot_event: 0.15,
                    q_char_reveal: 0.75,  // Seems like a character fact...
                    q_state_shift: 0.10,  // ...no state change...
                    q_scene_ended: 0.05,
                    q_already_known: 0.91,// ...because it's ALREADY in the card / active memory!
                };
                return new Response(JSON.stringify({
                    answers: body.questions.map(q => ({ type: 'predicate', name: q.name, probability: probs[q.name] ?? 0.1 })),
                }), { status: 200 });
            }
            archivistCalls += 1;
            throw new Error('Archivist should have been skipped on duplicate fact!');
        },
    };

    const dupRes = await runMemoryCurator({
        recentMessages: [{ name: 'Алиса', text: 'Я всё так же путешественница с рыжими волосами и боюсь глубокого озера.' }],
        knownCardInfo: 'Алиса — рыжеволосая путешественница.',
        activeInjectedMemories: [{ fileName: 'alice_fears.md', id: 'b_1111', text: 'Алиса боится глубокого озера.' }],
        filesMap: {},
        decisionSlot: { enabled: true, protocol: 'openai_decisions', baseUrl: 'http://mock/v1', model: 'gemini-decision-2' },
        archivistSlot: { enabled: true, protocol: 'openai_chat', baseUrl: 'http://mock/v1', model: 'gemini-helium' },
        transport: dupTransport,
    });
    assert.equal(dupRes.skipped, true);
    assert.equal(dupRes.reason, 'decision-duplicate-skip');
    assert.equal(archivistCalls, 0);

    // 7b. State shift + Scene Transition triggers Archivist AND creates single-block `_story_state.md` continuity anchor!
    const shiftTransport = {
        fetchImpl: async (url, init) => {
            const body = JSON.parse(init.body);
            if (url.endsWith('/v1/decisions')) {
                const probs = {
                    q_plot_event: 0.82,
                    q_char_reveal: 0.20,
                    q_state_shift: 0.89,
                    q_scene_ended: 0.84,
                    q_already_known: 0.12,
                };
                return new Response(JSON.stringify({
                    answers: body.questions.map(q => ({ type: 'predicate', name: q.name, probability: probs[q.name] ?? 0.1 })),
                }), { status: 200 });
            }
            const plan = {
                operations: [{
                    action: 'CREATE',
                    file: 'pendant.md',
                    title: 'Серебряный кулон',
                    hooks: ['кулон'],
                    blocks: [{ text: 'Серебряный кулон матери треснул во время шторма на переправе.' }],
                }],
                storyState: 'Локация: Прибрежная таверна (утро после шторма).\nЦель: Починить треснувший кулон у ювелира.',
            };
            return new Response(JSON.stringify({
                choices: [{ message: { content: JSON.stringify(plan) } }],
            }), { status: 200 });
        },
    };

    const shiftRes = await runMemoryCurator({
        recentMessages: [{ name: 'Алиса', text: 'Кулон треснул во время шторма. К утру мы добрались до прибрежной таверны.' }],
        filesMap: {},
        decisionSlot: { enabled: true, protocol: 'openai_decisions', baseUrl: 'http://mock/v1', model: 'gemini-decision-2' },
        archivistSlot: { enabled: true, protocol: 'openai_chat', baseUrl: 'http://mock/v1', model: 'gemini-helium' },
        transport: shiftTransport,
    });

    assert.equal(shiftRes.skipped, false);
    assert.equal(shiftRes.sceneBoundaryDetected, true);
    assert.ok(shiftRes.filesMap['pendant.md']);
    assert.ok(shiftRes.filesMap['_story_state.md']);

    const anchorDoc = parseMarkdownDocument(shiftRes.filesMap['_story_state.md'], '_story_state.md');
    assert.equal(anchorDoc.meta.kind, 'anchor');
    assert.equal(anchorDoc.blocks.length, 1);

    // Verify `_story_state.md` is NOT injected when `hasHiddenHistory === false`, and IS injected when `hasHiddenHistory === true`!
    const rawFiles = Object.entries(shiftRes.filesMap).map(([fileName, content]) => ({ scope: 'chat', fileName, content }));
    const noHideRecall = await retrieveMemoriesForTurn({
        messages: [{ name: 'Игрок', text: 'Что будем пить на завтрак?' }],
        rawFiles,
        hasHiddenHistory: false,
        config: { enableEmbeddings: false, enableDecisionGate: false },
    });
    assert.equal(noHideRecall.anchorText, '');

    const withHideRecall = await retrieveMemoriesForTurn({
        messages: [{ name: 'Игрок', text: 'Что будем пить на завтрак?' }],
        rawFiles,
        hasHiddenHistory: true,
        config: { enableEmbeddings: false, enableDecisionGate: false },
    });
    assert.match(withHideRecall.promptText, /Current Story & Scene Continuity Anchor/);
    assert.match(withHideRecall.promptText, /Прибрежная таверна/);
});

test('8. Zero-Loss Context Auto-Hide: Safety Harvest before native /hide, abort on harvest error, and 1-click Unhide rollback', async () => {
    // Build a 14-message chat where each message has ~120 tokens
    const makeChat = () => Array.from({ length: 14 }, (_, i) => ({
        is_user: i % 2 === 1,
        is_system: false,
        name: i % 2 === 1 ? 'Игрок' : 'Алиса',
        mes: `Сообщение #${i}: ` + 'Долгая сцена путешествия через туманный перевал с важными деталями сюжета. '.repeat(5),
    }));

    const config = {
        enabled: true,
        mode: 'tokens',
        thresholdTokens: 900,
        targetAfterHideRatio: 0.55,
        preserveRecentMessages: 4, // Always protect last 4 messages (#10..#13)
        keepFirstMessage: true,    // Always protect message #0 (greeting)
        harvestChunkMessages: 5,
    };

    // 8a. Safety guarantee: if Safety Harvest throws (e.g. network down), ZERO messages are hidden!
    const chatFail = makeChat();
    await assert.rejects(
        () => executeAutoHide({
            chat: chatFail,
            maxContextTokens: 2000,
            config,
            harvestChunkFn: async () => { throw new Error('Upstream Archivist timeout'); },
        }),
        /Upstream Archivist timeout/,
    );
    assert.equal(chatFail.some(m => m.is_system), false);

    // 8b. Normal execution: Safety Harvest runs FIRST on uncurated messages, THEN native hide marks old prefix (#1..#N) as `is_system = true`
    const chatOk = makeChat();
    const beforeMetrics = measureChatContext(chatOk, { maxContextTokens: 2000, config });
    assert.ok(beforeMetrics.totalActiveTokens > 900);

    const harvestedChunks = [];
    const hideCalls = [];

    const res = await executeAutoHide({
        chat: chatOk,
        hideState: { evacuatedUpTo: -1, batches: [] },
        maxContextTokens: 2000,
        config,
        harvestChunkFn: async payload => {
            // At harvest time, ZERO messages may be hidden yet!
            assert.equal(chatOk.some(m => m.is_system), false);
            harvestedChunks.push(payload);
        },
        hideRangeFn: async (start, end, unhide) => {
            hideCalls.push({ start, end, unhide });
            for (let i = start; i <= end; i++) {
                chatOk[i].is_system = !unhide;
            }
        },
    });

    assert.equal(res.executed, true);
    assert.ok(harvestedChunks.length >= 1);
    assert.equal(harvestedChunks[harvestedChunks.length - 1].updateSceneAnchor, true);

    // Message #0 (greeting) and last 4 messages (#10..#13) MUST remain visible!
    assert.equal(chatOk[0].is_system, false);
    assert.equal(chatOk[10].is_system, false);
    assert.equal(chatOk[11].is_system, false);
    assert.equal(chatOk[12].is_system, false);
    assert.equal(chatOk[13].is_system, false);
    // Older middle messages were hidden via native hideRangeFn(start, end, false)
    assert.equal(chatOk[1].is_system, true);
    assert.ok(res.afterMetrics.totalActiveTokens < beforeMetrics.totalActiveTokens);
    assert.ok(res.hideState.evacuatedUpTo >= 1);

    // 8c. 1-click Unhide rollback restores the exact hidden batch (`unhide = true`)!
    const rolled = await rollbackAutoHide({
        chat: chatOk,
        hideState: res.hideState,
        mode: 'last',
        hideRangeFn: async (start, end, unhide) => {
            for (let i = start; i <= end; i++) {
                chatOk[i].is_system = !unhide;
            }
        },
    });
    assert.equal(rolled.restored, true);
    assert.equal(chatOk.some(m => m.is_system), false);
    assert.equal(rolled.hideState.batches.length, 0);
});

test('9. Large-Vault Incremental Corpus Cache (1,200 files) & Server Plugin /bundle-delta zero-payload sync + external Obsidian edits', async () => {
    // 9a. 1,200-file IncrementalCorpusIndex: initial build parses 1,200 -> 2nd turn reparses 0 (O(1) hit) -> 1-file edit reparses ONLY 1!
    const index = new IncrementalCorpusIndex();
    const largeVault = Array.from({ length: 1200 }, (_, i) => ({
        scope: 'chat',
        fileName: `lore_${String(i).padStart(4, '0')}.md`,
        content: `---\ntitle: "Заметка #${i}"\nhooks: [Персонаж_${i}]\n---\n\n# Заметка #${i}\n\n<!-- sm:block id=b_${i} -->\nДолгосрочный факт номер ${i} о приключениях в северных землях.\n`,
    }));

    const firstSync = index.sync(largeVault);
    assert.equal(firstSync.blocks.length, 1200);
    assert.equal(firstSync.cacheStats.reparsedFiles, 1200);
    assert.equal(firstSync.cacheStats.unchangedHit, false);

    // Second turn with 0 changes -> instant O(1) hit, 0 files reparsed!
    const t0 = performance.now();
    const secondSync = index.sync(largeVault);
    const dtMs = performance.now() - t0;
    assert.equal(secondSync.cacheStats.unchangedHit, true);
    assert.equal(secondSync.cacheStats.reparsedFiles, 0);
    assert.equal(secondSync.cacheStats.reusedFiles, 1200);
    assert.ok(dtMs < 50, `Expected O(1) sync on 1,200 files in <50ms, took ${dtMs.toFixed(2)}ms`);

    // Modify ONLY file #42 and delete file #1199 -> reparses ONLY 1 file, reuses 1,198!
    const updatedVault = largeVault.slice(0, 1199).map((entry, idx) => (
        idx === 42
            ? { ...entry, content: entry.content + '\n<!-- sm:block id=b_extra42 -->\nАлиса нашла древний рунный клинок в кургане.\n' }
            : entry
    ));
    const thirdSync = index.sync(updatedVault);
    assert.equal(thirdSync.cacheStats.unchangedHit, false);
    assert.equal(thirdSync.cacheStats.reparsedFiles, 1);
    assert.equal(thirdSync.cacheStats.reusedFiles, 1198);
    assert.equal(thirdSync.cacheStats.removedFiles, 1);
    assert.equal(thirdSync.blocks.length, 1200); // 1199 files, with file #42 now having 2 blocks

    // Precompiled Russian inflection hook on file #42 still works cleanly via retrieveMemoriesForTurn + corpusIndex
    const hookTurn = await retrieveMemoriesForTurn({
        messages: [{ name: 'Игрок', text: 'Я спрашиваю Персонаж_42 про курган.' }],
        rawFiles: updatedVault,
        corpusIndex: index,
        config: { enableEmbeddings: false, enableDecisionGate: false },
    });
    assert.equal(hookTurn.trace.corpusCache.unchangedHit, true);
    assert.ok(hookTurn.injectedBlocks.some(b => b.fileName === 'lore_0042.md'));

    // 9b. Server plugin `/bundle-delta` transfers 0 file bodies when unchanged, and catches external Obsidian disk edits!
    const tmpVault = fs.mkdtempSync(path.join(os.tmpdir(), 'sillymory-delta-'));
    try {
        const routes = new Map();
        const router = {
            get: (p, h) => routes.set(`GET ${p}`, h),
            post: (p, h) => routes.set(`POST ${p}`, h),
        };
        const routeHits = { '/bundle': 0, '/bundle-delta': 0 };
        await initServerPlugin(router, { storageRoot: tmpVault });

        const store = new HybridMemoryStore({
            fetchImpl: async (url, init) => {
                const method = (init?.method || 'GET').toUpperCase();
                const sub = String(url).replace(/^\/api\/plugins\/sillymory/, '');
                if (routeHits[sub] !== undefined) routeHits[sub] += 1;
                const handler = routes.get(`${method} ${sub}`);
                let code = 200;
                let out = null;
                const req = { body: init?.body ? JSON.parse(init.body) : {} };
                const res = {
                    status(c) { code = c; return this; },
                    json(p) { out = p; return this; },
                };
                await handler(req, res);
                return new Response(JSON.stringify(out), { status: code });
            },
        });

        await store.applyFileChanges('chat', 'big_campaign', {
            changedFiles: [
                { fileName: 'a.md', content: '# A\n\nFact A' },
                { fileName: 'b.md', content: '# B\n\nFact B' },
            ],
        });

        // First load populates cache via `/bundle`
        const load1 = await store.loadAllFiles('chat', 'big_campaign');
        assert.equal(routeHits['/bundle'], 1);
        assert.equal(Object.keys(load1.filesMap).length, 2);

        // Second load with 0 disk edits uses `/bundle-delta` and reports `unchanged: true` (0 bodies transferred!)
        const load2 = await store.loadAllFiles('chat', 'big_campaign');
        assert.equal(routeHits['/bundle'], 1);
        assert.equal(routeHits['/bundle-delta'], 1);
        assert.equal(load2.deltaStats.unchanged, true);
        assert.equal(load2.deltaStats.changedCount, 0);

        // Simulate user editing `b.md` externally in Obsidian on disk!
        const bDiskPath = path.join(tmpVault, 'chats', 'big_campaign', 'b.md');
        fs.writeFileSync(bDiskPath, '# B\n\nFact B edited directly in Obsidian with longer text!', 'utf8');

        const load3 = await store.loadAllFiles('chat', 'big_campaign');
        assert.equal(routeHits['/bundle-delta'], 2);
        assert.equal(load3.deltaStats.unchanged, false);
        assert.equal(load3.deltaStats.changedCount, 1); // ONLY `b.md` transferred!
        assert.match(load3.filesMap['b.md'], /edited directly in Obsidian/);
    } finally {
        fs.rmSync(tmpVault, { recursive: true, force: true });
    }
});

test('10. SillyTavern Chat Completion maxContext bug regression: ignores hardcoded 2048 max_context when mainApi === "openai"', () => {
    const prevST = globalThis.SillyTavern;
    try {
        // Simulate real SillyTavern Chat Completion state:
        // `script.js` leaves `max_context = 2048`, while the user's real slider is `openai_max_context = 131072`!
        globalThis.SillyTavern = {
            getContext: () => ({
                mainApi: 'openai',
                maxContext: 2048,
                chatCompletionSettings: { openai_max_context: 131072, openai_max_tokens: 4096 },
            }),
        };

        assert.equal(getActiveMaxContextTokens({}), 131072);
        // Even when generate_interceptor passes `getMaxPromptTokens()` (131072 - 4096 = 126976), full ceiling 131072 wins!
        assert.equal(getActiveMaxContextTokens({}, 126976), 131072);

        // When switched to a Text Completion backend (`textgenerationwebui`), `textCompletionSettings` / `maxContext` is honored
        globalThis.SillyTavern = {
            getContext: () => ({
                mainApi: 'textgenerationwebui',
                maxContext: 32768,
                chatCompletionSettings: { openai_max_context: 131072 },
            }),
        };
        assert.equal(getActiveMaxContextTokens({}), 32768);
    } finally {
        globalThis.SillyTavern = prevST;
    }
});

test('11. Connection Manager profiles (legacy + ST v1.13 custom-connection) & /models dropdown discovery with secrets.json', async () => {
    const mockCtx = {
        mainApi: 'openai',
        chatCompletionSettings: {
            chat_completion_source: 'custom',
            custom_url: 'http://127.0.0.1:9090/v1',
            custom_model: 'gemini-3-flash',
        },
        extensionSettings: {
            connectionManager: {
                profiles: [
                    {
                        id: 'prof-legacy',
                        name: 'Мой Прокси',
                        api: 'custom',
                        'api-url': 'https://my-proxy.example.com/v1',
                        model: 'gemini-decision-2',
                        'secret-id': 'sec-uuid-1',
                    },
                    {
                        id: 'prof-v113',
                        name: 'Новый Custom Snapshot',
                        api: 'custom',
                        'custom-connection': {
                            version: 1,
                            settings: {
                                custom_url: 'https://v113-proxy.example.com/v1',
                                custom_model: 'gemini-helium',
                            },
                            credential: {
                                mode: 'reference',
                                key: 'api_key_custom',
                                id: 'sec-uuid-2',
                            },
                        },
                    },
                    {
                        id: 'prof-google',
                        name: 'Google AI Studio',
                        api: 'makersuite',
                        model: 'gemini-2.5-flash',
                    },
                ],
            },
        },
    };

    const leg = resolveTavernProfileConnection('prof-legacy', mockCtx);
    assert.equal(leg.baseUrl, 'https://my-proxy.example.com/v1');
    assert.equal(leg.model, 'gemini-decision-2');
    assert.equal(leg.secretId, 'sec-uuid-1');

    const snap = resolveTavernProfileConnection('prof-v113', mockCtx);
    assert.equal(snap.baseUrl, 'https://v113-proxy.example.com/v1');
    assert.equal(snap.model, 'gemini-helium');
    assert.equal(snap.secretId, 'sec-uuid-2');
    assert.equal(snap.secretKeyId, 'api_key_custom');

    const goog = resolveTavernProfileConnection('prof-google', mockCtx);
    assert.equal(goog.baseUrl, 'https://generativelanguage.googleapis.com/v1beta/openai');
    assert.equal(goog.secretKeyId, 'api_key_makersuite');

    const cur = resolveTavernProfileConnection('__current__', mockCtx);
    assert.equal(cur.baseUrl, 'http://127.0.0.1:9090/v1');
    assert.equal(cur.model, 'gemini-3-flash');

    // Now test server plugin `/models` endpoint with real `secrets.json` key injection for both OpenAI & Google Native!
    const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'sillymory-models-'));
    const prevDataRoot = globalThis.DATA_ROOT;
    try {
        globalThis.DATA_ROOT = tmpRoot;
        const userDir = path.join(tmpRoot, 'default-user');
        fs.mkdirSync(userDir, { recursive: true });
        fs.writeFileSync(path.join(userDir, 'secrets.json'), JSON.stringify({
            api_key_custom: [{ id: 'sec-uuid-1', label: 'Proxy Key', value: 'sk-from-st-secrets', active: true }],
            api_key_makersuite: [{ id: 'sec-goog-1', label: 'Gemini Key', value: 'AIza-from-st-secrets', active: true }],
        }), 'utf8');

        const seenCalls = [];
        const upstreamFetch = async (url, init) => {
            seenCalls.push({ url, headers: init?.headers || {} });
            if (url === 'https://my-proxy.example.com/v1/models') {
                assert.equal(init.headers['Authorization'], 'Bearer sk-from-st-secrets');
                return new Response(JSON.stringify({
                    data: [
                        { id: 'gemini-helium' },
                        { id: 'gemini-decision-2' },
                        { id: 'gemini-embedding-2' },
                    ],
                }), { status: 200 });
            }
            if (url.startsWith('https://generativelanguage.googleapis.com/v1beta/models')) {
                assert.equal(init.headers['x-goog-api-key'], 'AIza-from-st-secrets');
                return new Response(JSON.stringify({
                    models: [
                        { name: 'models/gemini-2.5-flash' },
                        { name: 'models/gemini-embedding-001' },
                    ],
                }), { status: 200 });
            }
            throw new Error(`Unexpected models URL: ${url}`);
        };

        const { router, dispatch } = createMockExpressRouter();
        await initServerPlugin(router, { storageRoot: path.join(userDir, 'sillymory'), fetchImpl: upstreamFetch });

        const store = new HybridMemoryStore({
            fetchImpl: (url, init) => dispatch(url, init),
        });

        const transport = {
            useServerProxy: true,
            serverProxy: p => store.proxyExternalRequest(p),
            fetchModels: p => store.fetchExternalModels(p),
        };

        const oaiModels = await fetchAvailableModels({
            slotConfig: {
                protocol: 'openai_decisions',
                baseUrl: 'https://my-proxy.example.com/v1',
                secretId: 'sec-uuid-1',
            },
            transport,
        });
        assert.deepEqual(oaiModels, ['gemini-decision-2', 'gemini-embedding-2', 'gemini-helium']);

        const googleModels = await fetchAvailableModels({
            slotConfig: {
                protocol: 'google_generate',
                baseUrl: 'https://generativelanguage.googleapis.com/v1beta',
                secretKeyId: 'api_key_makersuite',
            },
            transport,
        });
        assert.deepEqual(googleModels, ['gemini-2.5-flash', 'gemini-embedding-001']);
        assert.equal(seenCalls.length, 2);
    } finally {
        globalThis.DATA_ROOT = prevDataRoot;
        fs.rmSync(tmpRoot, { recursive: true, force: true });
    }
});

test('12. Storage plugin probe retries after SillyTavern is restarted without reloading the extension', async () => {
    let online = false;
    const store = new HybridMemoryStore({
        fetchImpl: async () => online
            ? new Response(JSON.stringify({ ok: true, plugin: 'sillymory', storageRoot: '/data/default-user/sillymory' }), { status: 200 })
            : new Response('offline', { status: 503 }),
    });

    assert.equal(await store.probePlugin(), false);
    online = true;
    assert.equal(await store.probePlugin(), true);
    assert.equal(store.storagePathHint, '/data/default-user/sillymory');
});

test('13. Native fetch is bound when the store calls the real browser transport', async () => {
    const previousFetch = globalThis.fetch;
    const receiver = { expected: 'globalThis' };
    globalThis.fetch = function () {
        assert.equal(this, globalThis);
        return Promise.resolve(new Response(JSON.stringify({
            ok: true,
            plugin: 'sillymory',
            storageRoot: '/data/default-user/sillymory',
        }), { status: 200 }));
    };
    try {
        const store = new HybridMemoryStore();
        assert.equal(await store.probePlugin(), true);
        assert.equal(store.storagePathHint, '/data/default-user/sillymory');
    } finally {
        globalThis.fetch = previousFetch;
    }
});
