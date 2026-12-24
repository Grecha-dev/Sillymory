/**
 * Sillymory — Self-Organizing Structural Memory Operations Engine ("Auto-Obsidian").
 *
 * Supported operations:
 *   - `CREATE`  : Create a new `.md` memory file with initial blocks & hooks.
 *   - `UPDATE`  : Append new blocks or update specific block IDs / hooks in an existing `.md` file.
 *   - `SPLIT`   : Split a bloated `.md` file into N topic files by redistributing block IDs (`1..N` or `b_xxxx`),
 *                 copying ORIGINAL block text byte-for-byte without LLM rewriting, and converting `source`
 *                 into a navigation index (`# Title\n- [[target_a]]\n- [[target_b]]`).
 *   - `MERGE`   : Combine 2+ `.md` files into a target `.md` file, preserving every original block verbatim
 *                 and archiving/removing absorbed source files.
 *   - `MOVE`    : Move specific block IDs from `source` to `target` verbatim without data loss.
 *   - `LINK`    : Add bidirectional or directional `[[wiki-links]]` between files/blocks.
 *   - `ARCHIVE` : Mark a file `archived: true` so it stays on disk for history/inspection without entering active retrieval.
 *   - `SKIP`    : Explicit no-op.
 *
 * Safety invariants enforced BEFORE writing anything:
 *   1. Block-conservation invariant on `SPLIT` / `MERGE` / `MOVE`:
 *      Every source block ID must appear in the output set (0 blocks dropped, 0 blocks rewritten).
 *   2. Cycle protection (`MERGE ↔ SPLIT` oscillation lock):
 *      Tracks structural lineage signatures & turn locks (`minBlocksForSplit`, `reorgCooldownTurns`,
 *      anti-oscillation hash set preventing immediate inverse `MERGE` of a recent `SPLIT` or vice versa).
 *   3. Transaction journal & Undo (`undoLastTransaction`):
 *      Every executed plan records full pre-image snapshots of touched files (`beforeContent`, `existedBefore`)
 *      so any operation (or batch of operations) can be rolled back atomically in 1 click.
 */

import {
    contentHash,
    fnv1aHex,
    makeBlockId,
    normalizeStringList,
    parseMarkdownDocument,
    sanitizeFileName,
    serializeMarkdownDocument,
    toWikiStem,
} from './markdownBlocks.js';
import { evaluateDecisions, extractJsonObject, generateArchivistText } from './apiClients.js';

export const VALID_ACTIONS = Object.freeze([
    'CREATE',
    'UPDATE',
    'MERGE',
    'SPLIT',
    'MOVE',
    'LINK',
    'ARCHIVE',
    'SKIP',
]);

export const STORY_STATE_FILE = '_story_state.md';

export const DEFAULT_ORGANIZER_CONFIG = Object.freeze({
    checkEveryMessages: 4,         // Check write/reorg gate every N messages
    writeGateThreshold: 0.60,      // Decision-2 probability threshold across importance radar detectors
    reorgGateThreshold: 0.65,      // Decision-2 probability threshold to reorganize files
    duplicateGateThreshold: 0.78,  // If q_already_known >= this AND no contradiction/scene shift, skip redundant write
    minBlocksForSplit: 6,          // Never SPLIT a file with fewer than N blocks
    maxUndoEntries: 25,            // Keep up to 25 undo snapshots per scope
    reorgLockTurns: 10,            // Cooldown turns before a split/merged file family can undergo inverse op
});

/**
 * Resolve a block selector from an LLM structural plan against `doc.blocks`.
 * Accepts EITHER:
 *   - Exact block ID (`"b_7f2c9a10"`)
 *   - 1-based block number (`1`, `"1"`, `3`) as shown in the numbered block prompt!
 */
export function resolveBlockId(selector, blocks) {
    if (!Array.isArray(blocks) || blocks.length === 0) return null;
    const raw = String(selector ?? '').trim();
    if (!raw) return null;

    const direct = blocks.find(b => b.id === raw);
    if (direct) return direct.id;

    if (/^\d+$/.test(raw)) {
        const idx = Number(raw) - 1; // 1-based index
        if (idx >= 0 && idx < blocks.length) {
            return blocks[idx].id;
        }
    }
    return null;
}

function computeBlockSetSignature(blockIds) {
    return fnv1aHex([...blockIds].sort().join('|'));
}

/**
 * Validate and apply a single structural operation (or an array of operations) against an in-memory file map,
 * returning the updated file map + an atomic undo transaction entry.
 *
 * `filesMap`: `Record<fileName, markdownContentString>`
 * `guardState`: `{ lockMap: Record<signatureOrFile, number>, recentLineages: Array<{ op: 'SPLIT'|'MERGE', blockSetSig: string, turn: number }> }`
 */
export function applyMemoryOperations({
    operations,
    filesMap,
    turnNumber = 1,
    guardState = {},
    config = {},
}) {
    const cfg = { ...DEFAULT_ORGANIZER_CONFIG, ...config };
    const opList = Array.isArray(operations) ? operations : [operations];
    const workingFiles = { ...(filesMap || {}) };
    const nextGuard = {
        lockMap: { ...(guardState?.lockMap || {}) },
        recentLineages: Array.isArray(guardState?.recentLineages) ? [...guardState.recentLineages] : [],
    };

    const preImages = new Map(); // fileName -> { existed: boolean, content: string }
    const capturePreImage = fileName => {
        if (!preImages.has(fileName)) {
            const existed = Object.prototype.hasOwnProperty.call(workingFiles, fileName);
            preImages.set(fileName, {
                existed,
                content: existed ? workingFiles[fileName] : '',
            });
        }
    };

    const applied = [];
    const rejected = [];

    for (const rawOp of opList) {
        if (!rawOp || typeof rawOp !== 'object') continue;
        const action = String(rawOp.action || 'SKIP').trim().toUpperCase();
        if (!VALID_ACTIONS.includes(action)) {
            rejected.push({ op: rawOp, reason: `Invalid action: ${action}` });
            continue;
        }
        if (action === 'SKIP') {
            applied.push({ action: 'SKIP' });
            continue;
        }

        try {
            if (action === 'CREATE') {
                applyCreate(rawOp, workingFiles, capturePreImage, applied);
            } else if (action === 'UPDATE') {
                applyUpdate(rawOp, workingFiles, capturePreImage, applied);
            } else if (action === 'SPLIT') {
                applySplit(rawOp, workingFiles, capturePreImage, applied, nextGuard, turnNumber, cfg);
            } else if (action === 'MERGE') {
                applyMerge(rawOp, workingFiles, capturePreImage, applied, nextGuard, turnNumber, cfg);
            } else if (action === 'MOVE') {
                applyMove(rawOp, workingFiles, capturePreImage, applied);
            } else if (action === 'LINK') {
                applyLink(rawOp, workingFiles, capturePreImage, applied);
            } else if (action === 'ARCHIVE') {
                applyArchive(rawOp, workingFiles, capturePreImage, applied);
            }
        } catch (err) {
            rejected.push({ op: rawOp, reason: err?.message || String(err) });
        }
    }

    // Build delta & undo snapshot only for files that actually changed
    const changedFiles = [];
    const deletedFiles = [];
    const undoSnapshots = [];

    for (const [fileName, pre] of preImages.entries()) {
        const existsNow = Object.prototype.hasOwnProperty.call(workingFiles, fileName);
        const nowContent = existsNow ? workingFiles[fileName] : '';
        if (pre.existed === existsNow && pre.content === nowContent) continue;

        undoSnapshots.push({
            fileName,
            existedBefore: pre.existed,
            beforeContent: pre.content,
            existedAfter: existsNow,
            afterHash: existsNow ? contentHash(nowContent) : '',
        });

        if (existsNow) changedFiles.push({ fileName, content: nowContent });
        else deletedFiles.push(fileName);
    }

    const transaction = undoSnapshots.length > 0
        ? {
            txId: `tx_${Date.now().toString(36)}_${fnv1aHex(`${turnNumber}:${undoSnapshots.map(s => s.fileName).join(',')}`)}`,
            timestamp: new Date().toISOString(),
            turnNumber,
            summary: applied.filter(a => a.action !== 'SKIP').map(a => a.summary || a.action).join('; '),
            applied,
            snapshots: undoSnapshots,
        }
        : null;

    // Trim lineage history
    if (nextGuard.recentLineages.length > 50) {
        nextGuard.recentLineages = nextGuard.recentLineages.slice(-50);
    }

    return {
        filesMap: workingFiles,
        changedFiles,
        deletedFiles,
        applied,
        rejected,
        transaction,
        guardState: nextGuard,
    };
}

/**
 * Roll back a previously recorded transaction against `filesMap`.
 */
export function undoMemoryTransaction({ transaction, filesMap }) {
    if (!transaction || !Array.isArray(transaction.snapshots)) {
        throw new Error('No valid transaction to undo');
    }

    const nextFiles = { ...(filesMap || {}) };
    const changedFiles = [];
    const deletedFiles = [];

    for (const snap of transaction.snapshots) {
        if (snap.existedBefore) {
            nextFiles[snap.fileName] = snap.beforeContent;
            changedFiles.push({ fileName: snap.fileName, content: snap.beforeContent });
        } else {
            delete nextFiles[snap.fileName];
            deletedFiles.push(snap.fileName);
        }
    }

    return {
        filesMap: nextFiles,
        changedFiles,
        deletedFiles,
        restoredCount: transaction.snapshots.length,
    };
}

// ============================================================================
// INDIVIDUAL STRUCTURAL OPERATORS
// ============================================================================

function applyCreate(op, workingFiles, capturePreImage, applied) {
    const fileName = sanitizeFileName(op.file || op.target);
    if (!fileName) throw new Error('CREATE requires a valid target filename');

    if (Object.prototype.hasOwnProperty.call(workingFiles, fileName)) {
        // Redirect CREATE on an existing file cleanly into non-destructive UPDATE append!
        return applyUpdate({ ...op, action: 'UPDATE', file: fileName }, workingFiles, capturePreImage, applied);
    }

    const rawBlocks = normalizeIncomingBlocks(op.blocks || op.content);
    if (rawBlocks.length === 0) throw new Error('CREATE requires at least one non-empty memory block');

    capturePreImage(fileName);
    const usedIds = new Set();
    const isAnchorFile = fileName.toLowerCase() === STORY_STATE_FILE || op.kind === 'anchor';
    const doc = {
        fileName,
        title: String(op.title || (isAnchorFile ? 'Текущее состояние сцены' : fileName.replace(/\.md$/i, '').replace(/[_-]+/g, ' '))).trim(),
        meta: {
            hooks: normalizeStringList(op.hooks || []),
            links: normalizeStringList(op.links || []).map(toWikiStem),
            archived: false,
            kind: isAnchorFile ? 'anchor' : 'memory',
        },
        blocks: (isAnchorFile ? rawBlocks.slice(-1) : rawBlocks).map((b, idx) => ({
            id: makeBlockId(`${fileName}:${idx}:${b.text}`, usedIds),
            text: b.text,
            hooks: normalizeStringList(b.hooks || []),
            links: normalizeStringList(b.links || []).map(toWikiStem),
        })),
    };

    workingFiles[fileName] = serializeMarkdownDocument(doc);
    applied.push({
        action: 'CREATE',
        file: fileName,
        blocksAdded: doc.blocks.length,
        summary: `CREATE ${fileName} (${doc.blocks.length} blocks)`,
    });
}

function applyUpdate(op, workingFiles, capturePreImage, applied) {
    const fileName = sanitizeFileName(op.file || op.target);
    if (!fileName) throw new Error('UPDATE requires a valid filename');

    if (!Object.prototype.hasOwnProperty.call(workingFiles, fileName)) {
        return applyCreate({ ...op, action: 'CREATE', file: fileName }, workingFiles, capturePreImage, applied);
    }

    const doc = parseMarkdownDocument(workingFiles[fileName], fileName);
    if (doc.meta.kind === 'index') {
        throw new Error(`Cannot append raw memory blocks to navigation index file ${fileName}; update one of its linked subfiles instead`);
    }

    const usedIds = new Set(doc.blocks.map(b => b.id));
    let touched = 0;

    // 1. Optional targeted replacement of existing block IDs (when consolidating/updating a specific fact)
    if (Array.isArray(op.replaceBlocks)) {
        for (const rep of op.replaceBlocks) {
            const targetId = resolveBlockId(rep?.id, doc.blocks);
            const newText = String(rep?.text ?? '').trim();
            if (!targetId || !newText) continue;
            const blk = doc.blocks.find(b => b.id === targetId);
            if (blk) {
                blk.text = newText;
                if (rep.hooks) blk.hooks = normalizeStringList([...blk.hooks, ...normalizeStringList(rep.hooks)]);
                if (rep.links) blk.links = normalizeStringList([...blk.links, ...normalizeStringList(rep.links).map(toWikiStem)]);
                touched += 1;
            }
        }
    }

    const isAnchorFile = fileName.toLowerCase() === STORY_STATE_FILE || doc.meta.kind === 'anchor';
    if (isAnchorFile) {
        doc.meta.kind = 'anchor';
        const incomingAnchor = normalizeIncomingBlocks(op.blocks || op.appendBlocks || op.content);
        if (incomingAnchor.length > 0) {
            const latestText = incomingAnchor[incomingAnchor.length - 1].text;
            const prevText = doc.blocks[0]?.text || '';
            if (contentHash(latestText) !== contentHash(prevText)) {
                doc.blocks = [{
                    id: doc.blocks[0]?.id || makeBlockId(`${fileName}:0:${latestText}`, new Set()),
                    text: latestText,
                    hooks: [],
                    links: [],
                    hash: contentHash(latestText),
                }];
                touched += 1;
            }
        }
    }

    // 2. Append new blocks (deduplicating identical text hashes) — skipped for single-block scene anchor
    const existingHashes = new Set(doc.blocks.map(b => contentHash(b.text)));
    const incoming = isAnchorFile ? [] : normalizeIncomingBlocks(op.blocks || op.appendBlocks || op.content);
    for (const item of incoming) {
        const h = contentHash(item.text);
        if (existingHashes.has(h)) continue;
        existingHashes.add(h);
        doc.blocks.push({
            id: makeBlockId(`${fileName}:${doc.blocks.length}:${item.text}`, usedIds),
            text: item.text,
            hooks: normalizeStringList(item.hooks || []),
            links: normalizeStringList(item.links || []).map(toWikiStem),
            hash: h,
        });
        touched += 1;
    }

    if (op.hooks) {
        doc.meta.hooks = normalizeStringList([...doc.meta.hooks, ...normalizeStringList(op.hooks)]);
        touched += 1;
    }
    if (op.links) {
        doc.meta.links = normalizeStringList([...doc.meta.links, ...normalizeStringList(op.links).map(toWikiStem)]);
        touched += 1;
    }
    if (op.archived === false && doc.meta.archived) {
        doc.meta.archived = false;
        touched += 1;
    }

    if (touched === 0) return;

    capturePreImage(fileName);
    workingFiles[fileName] = serializeMarkdownDocument(doc);
    applied.push({
        action: 'UPDATE',
        file: fileName,
        touched,
        summary: `UPDATE ${fileName}`,
    });
}

function applySplit(op, workingFiles, capturePreImage, applied, guardState, turnNumber, cfg) {
    const sourceName = sanitizeFileName(op.source);
    if (!sourceName || !Object.prototype.hasOwnProperty.call(workingFiles, sourceName)) {
        throw new Error(`SPLIT source file not found: ${op.source}`);
    }

    const sourceDoc = parseMarkdownDocument(workingFiles[sourceName], sourceName);
    if (sourceDoc.meta.kind === 'index') {
        throw new Error(`SPLIT refused: ${sourceName} is already a navigation index`);
    }
    if (sourceDoc.blocks.length < cfg.minBlocksForSplit && !op.force) {
        throw new Error(`SPLIT refused: ${sourceName} has only ${sourceDoc.blocks.length} blocks (minimum is ${cfg.minBlocksForSplit})`);
    }

    // Cycle protection: refuse splitting a block-set that was recently MERGEd within reorgLockTurns!
    const allSourceIds = sourceDoc.blocks.map(b => b.id);
    const blockSetSig = computeBlockSetSignature(allSourceIds);
    const recentMerge = guardState.recentLineages.find(
        entry => entry.op === 'MERGE' && entry.blockSetSig === blockSetSig && (turnNumber - entry.turn) < cfg.reorgLockTurns,
    );
    if (recentMerge && !op.force) {
        throw new Error(`SPLIT cycle guard triggered: ${sourceName} was recently created via MERGE on turn ${recentMerge.turn}`);
    }
    const fileLockTurn = guardState.lockMap[sourceName];
    if (typeof fileLockTurn === 'number' && (turnNumber - fileLockTurn) < cfg.reorgLockTurns && !op.force) {
        throw new Error(`SPLIT cooldown guard: ${sourceName} was reorganized recently on turn ${fileLockTurn}`);
    }

    const targets = Array.isArray(op.targets) ? op.targets : [];
    if (targets.length < 2) {
        throw new Error('SPLIT requires at least 2 target files');
    }

    const blockById = new Map(sourceDoc.blocks.map(b => [b.id, b]));
    const assignedIds = new Set();
    const targetPlans = [];

    for (const tgt of targets) {
        const targetFile = sanitizeFileName(tgt?.file);
        if (!targetFile || targetFile === sourceName) {
            throw new Error(`Invalid SPLIT target filename: ${tgt?.file}`);
        }
        const selectors = Array.isArray(tgt?.blocks) ? tgt.blocks : [];
        const resolvedBlocks = [];
        for (const sel of selectors) {
            const id = resolveBlockId(sel, sourceDoc.blocks);
            if (!id) {
                throw new Error(`SPLIT target ${targetFile} references unknown block selector "${sel}"`);
            }
            if (assignedIds.has(id)) {
                throw new Error(`SPLIT duplicate assignment of block "${id}" across multiple target files`);
            }
            assignedIds.add(id);
            resolvedBlocks.push(blockById.get(id));
        }
        if (resolvedBlocks.length === 0) {
            throw new Error(`SPLIT target ${targetFile} received 0 blocks`);
        }
        targetPlans.push({
            fileName: targetFile,
            title: String(tgt.title || `${sourceDoc.title} — ${targetFile.replace(/\.md$/i, '').replace(/[_-]+/g, ' ')}`).trim(),
            hooks: normalizeStringList([...(sourceDoc.meta.hooks || []), ...(normalizeStringList(tgt.hooks || []))]),
            blocks: resolvedBlocks,
        });
    }

    // STRICT BLOCK CONSERVATION CHECK: Every single block in sourceDoc MUST be accounted for!
    const missingIds = allSourceIds.filter(id => !assignedIds.has(id));
    if (missingIds.length > 0) {
        throw new Error(`SPLIT integrity violation: blocks [${missingIds.join(', ')}] were omitted from targets — refusing to lose memory blocks`);
    }

    // Commit target files preserving original block IDs and verbatim original text!
    const createdStems = [];
    for (const plan of targetPlans) {
        capturePreImage(plan.fileName);
        const existingDoc = Object.prototype.hasOwnProperty.call(workingFiles, plan.fileName)
            ? parseMarkdownDocument(workingFiles[plan.fileName], plan.fileName)
            : null;

        const mergedBlocks = existingDoc && existingDoc.meta.kind !== 'index'
            ? [...existingDoc.blocks, ...plan.blocks]
            : plan.blocks;

        const stem = toWikiStem(plan.fileName);
        createdStems.push(stem);

        const outDoc = {
            fileName: plan.fileName,
            title: existingDoc?.title || plan.title,
            meta: {
                hooks: normalizeStringList([...(existingDoc?.meta?.hooks || []), ...plan.hooks]),
                links: normalizeStringList([...(existingDoc?.meta?.links || []), toWikiStem(sourceName)]),
                archived: false,
                kind: 'memory',
            },
            blocks: mergedBlocks.map(b => ({
                id: b.id, // Preserve original block ID!
                text: b.text, // Byte-for-byte verbatim original text!
                hooks: b.hooks,
                links: b.links,
            })),
        };
        workingFiles[plan.fileName] = serializeMarkdownDocument(outDoc);
        guardState.lockMap[plan.fileName] = turnNumber;
    }

    // Convert source file into an Obsidian-style navigation index!
    capturePreImage(sourceName);
    const navLines = createdStems.map(stem => `- [[${stem}]]`).join('\n');
    const indexDoc = {
        fileName: sourceName,
        title: sourceDoc.title,
        meta: {
            hooks: sourceDoc.meta.hooks,
            links: createdStems,
            archived: false,
            kind: 'index',
        },
        blocks: [
            {
                id: makeBlockId(`${sourceName}:index:${navLines}`),
                text: navLines,
                hooks: [],
                links: createdStems,
            },
        ],
    };
    workingFiles[sourceName] = serializeMarkdownDocument(indexDoc);
    guardState.lockMap[sourceName] = turnNumber;
    guardState.recentLineages.push({
        op: 'SPLIT',
        blockSetSig,
        files: targetPlans.map(p => p.fileName),
        source: sourceName,
        turn: turnNumber,
    });

    applied.push({
        action: 'SPLIT',
        source: sourceName,
        targets: targetPlans.map(t => t.fileName),
        blocksPreserved: allSourceIds.length,
        summary: `SPLIT ${sourceName} → ${targetPlans.map(t => t.fileName).join(', ')}`,
    });
}

function applyMerge(op, workingFiles, capturePreImage, applied, guardState, turnNumber, cfg) {
    const rawSources = Array.isArray(op.sources) ? op.sources : [];
    const sourceNames = [...new Set(rawSources.map(sanitizeFileName).filter(Boolean))];
    if (sourceNames.length < 2) {
        throw new Error('MERGE requires at least 2 distinct source files');
    }

    for (const src of sourceNames) {
        if (!Object.prototype.hasOwnProperty.call(workingFiles, src)) {
            throw new Error(`MERGE source file not found: ${src}`);
        }
    }

    const targetName = sanitizeFileName(op.target) || sourceNames[0];
    const sourceDocs = sourceNames.map(name => parseMarkdownDocument(workingFiles[name], name));

    const collectedBlocks = [];
    const allBlockIds = [];
    const seenIds = new Set();
    const seenHashes = new Set();
    const mergedHooks = [];
    const mergedLinks = [];

    for (const doc of sourceDocs) {
        if (doc.meta.kind === 'index') continue;
        mergedHooks.push(...doc.meta.hooks);
        mergedLinks.push(...doc.meta.links);
        for (const blk of doc.blocks) {
            allBlockIds.push(blk.id);
            if (seenHashes.has(blk.hash)) continue;
            seenHashes.add(blk.hash);
            const id = seenIds.has(blk.id) ? makeBlockId(`${targetName}:${blk.id}:${blk.text}`, seenIds) : blk.id;
            seenIds.add(id);
            collectedBlocks.push({
                id,
                text: blk.text, // Verbatim original text!
                hooks: blk.hooks,
                links: blk.links.filter(l => !sourceNames.map(toWikiStem).map(s => s.toLowerCase()).includes(l.toLowerCase())),
            });
        }
    }

    if (collectedBlocks.length === 0) {
        throw new Error('MERGE found 0 non-index memory blocks across sources');
    }

    // Cycle protection: refuse merging a block-set that was recently SPLIT within reorgLockTurns!
    const blockSetSig = computeBlockSetSignature(allBlockIds);
    const recentSplit = guardState.recentLineages.find(
        entry => entry.op === 'SPLIT' && entry.blockSetSig === blockSetSig && (turnNumber - entry.turn) < cfg.reorgLockTurns,
    );
    if (recentSplit && !op.force) {
        throw new Error(`MERGE cycle guard triggered: these files were SPLIT on turn ${recentSplit.turn} — refusing MERGE↔SPLIT loop`);
    }
    for (const src of sourceNames) {
        const lockTurn = guardState.lockMap[src];
        if (typeof lockTurn === 'number' && (turnNumber - lockTurn) < cfg.reorgLockTurns && !op.force) {
            throw new Error(`MERGE cooldown guard: ${src} was reorganized recently on turn ${lockTurn}`);
        }
    }

    // If target already existed and wasn't one of sourceNames, include its existing blocks first!
    if (Object.prototype.hasOwnProperty.call(workingFiles, targetName) && !sourceNames.includes(targetName)) {
        const existingTarget = parseMarkdownDocument(workingFiles[targetName], targetName);
        if (existingTarget.meta.kind !== 'index') {
            mergedHooks.unshift(...existingTarget.meta.hooks);
            mergedLinks.unshift(...existingTarget.meta.links);
            const preBlocks = [];
            for (const blk of existingTarget.blocks) {
                if (seenHashes.has(blk.hash)) continue;
                seenHashes.add(blk.hash);
                const id = seenIds.has(blk.id) ? makeBlockId(`${targetName}:${blk.id}`, seenIds) : blk.id;
                seenIds.add(id);
                preBlocks.push({ id, text: blk.text, hooks: blk.hooks, links: blk.links });
            }
            collectedBlocks.unshift(...preBlocks);
        }
    }

    capturePreImage(targetName);
    const absorbedStemsLower = new Set(
        sourceNames.filter(n => n !== targetName).map(n => toWikiStem(n).toLowerCase()),
    );

    const outDoc = {
        fileName: targetName,
        title: String(op.title || sourceDocs[0]?.title || targetName.replace(/\.md$/i, '')).trim(),
        meta: {
            hooks: normalizeStringList([...mergedHooks, ...normalizeStringList(op.hooks || [])]),
            links: normalizeStringList(mergedLinks).filter(l => !absorbedStemsLower.has(l.toLowerCase())),
            archived: false,
            kind: 'memory',
        },
        blocks: collectedBlocks,
    };

    workingFiles[targetName] = serializeMarkdownDocument(outDoc);

    // Delete absorbed source files (pre-image captured so Undo restores every single one!)
    for (const src of sourceNames) {
        if (src === targetName) continue;
        capturePreImage(src);
        delete workingFiles[src];
    }

    // Also update any navigation index file whose links pointed solely to the merged children
    const targetStem = toWikiStem(targetName);
    for (const [fName, content] of Object.entries(workingFiles)) {
        if (fName === targetName) continue;
        const doc = parseMarkdownDocument(content, fName);
        const updatedLinks = doc.meta.links.map(l => (absorbedStemsLower.has(l.toLowerCase()) ? targetStem : l));
        const deduped = normalizeStringList(updatedLinks);
        if (JSON.stringify(deduped) !== JSON.stringify(doc.meta.links)) {
            capturePreImage(fName);
            doc.meta.links = deduped;
            if (doc.meta.kind === 'index' && doc.blocks[0]) {
                doc.blocks[0].text = deduped.map(s => `- [[${s}]]`).join('\n');
                doc.blocks[0].links = deduped;
            }
            workingFiles[fName] = serializeMarkdownDocument(doc);
        }
    }

    guardState.lockMap[targetName] = turnNumber;
    guardState.recentLineages.push({
        op: 'MERGE',
        blockSetSig: computeBlockSetSignature(collectedBlocks.map(b => b.id)),
        target: targetName,
        turn: turnNumber,
    });

    applied.push({
        action: 'MERGE',
        sources: sourceNames,
        target: targetName,
        blocksPreserved: collectedBlocks.length,
        summary: `MERGE [${sourceNames.join(', ')}] → ${targetName}`,
    });
}

function applyMove(op, workingFiles, capturePreImage, applied) {
    const sourceName = sanitizeFileName(op.source);
    const targetName = sanitizeFileName(op.target);
    if (!sourceName || !targetName || sourceName === targetName) {
        throw new Error('MOVE requires distinct valid source and target filenames');
    }
    if (!Object.prototype.hasOwnProperty.call(workingFiles, sourceName)) {
        throw new Error(`MOVE source not found: ${sourceName}`);
    }

    const sourceDoc = parseMarkdownDocument(workingFiles[sourceName], sourceName);
    const selectors = Array.isArray(op.blocks) ? op.blocks : [];
    if (selectors.length === 0) throw new Error('MOVE requires non-empty blocks list');

    const moveIds = new Set();
    for (const sel of selectors) {
        const id = resolveBlockId(sel, sourceDoc.blocks);
        if (!id) throw new Error(`MOVE block selector "${sel}" not found in ${sourceName}`);
        moveIds.add(id);
    }

    const movingBlocks = sourceDoc.blocks.filter(b => moveIds.has(b.id));
    const remainingBlocks = sourceDoc.blocks.filter(b => !moveIds.has(b.id));

    const targetExists = Object.prototype.hasOwnProperty.call(workingFiles, targetName);
    const targetDoc = targetExists
        ? parseMarkdownDocument(workingFiles[targetName], targetName)
        : {
            fileName: targetName,
            title: String(op.targetTitle || targetName.replace(/\.md$/i, '').replace(/[_-]+/g, ' ')),
            meta: { hooks: [...sourceDoc.meta.hooks], links: [], archived: false, kind: 'memory' },
            blocks: [],
        };

    capturePreImage(sourceName);
    capturePreImage(targetName);

    targetDoc.blocks.push(
        ...movingBlocks.map(b => ({
            id: b.id,
            text: b.text, // Verbatim original text!
            hooks: b.hooks,
            links: b.links,
        })),
    );
    workingFiles[targetName] = serializeMarkdownDocument(targetDoc);

    if (remainingBlocks.length === 0) {
        delete workingFiles[sourceName];
    } else {
        sourceDoc.blocks = remainingBlocks;
        workingFiles[sourceName] = serializeMarkdownDocument(sourceDoc);
    }

    applied.push({
        action: 'MOVE',
        source: sourceName,
        target: targetName,
        movedCount: movingBlocks.length,
        summary: `MOVE ${movingBlocks.length} blocks: ${sourceName} → ${targetName}`,
    });
}

function applyLink(op, workingFiles, capturePreImage, applied) {
    const sourceName = sanitizeFileName(op.source || op.file);
    const rawTargets = Array.isArray(op.targets)
        ? op.targets
        : op.target
            ? [op.target]
            : [];
    const targetNames = rawTargets.map(sanitizeFileName).filter(Boolean);

    if (!sourceName || !Object.prototype.hasOwnProperty.call(workingFiles, sourceName) || targetNames.length === 0) {
        throw new Error('LINK requires an existing source file and at least one target');
    }

    const bidirectional = op.bidirectional !== false;
    const sourceDoc = parseMarkdownDocument(workingFiles[sourceName], sourceName);
    const targetStems = targetNames.map(toWikiStem);

    capturePreImage(sourceName);
    sourceDoc.meta.links = normalizeStringList([...sourceDoc.meta.links, ...targetStems]);
    workingFiles[sourceName] = serializeMarkdownDocument(sourceDoc);

    if (bidirectional) {
        const sourceStem = toWikiStem(sourceName);
        for (const tName of targetNames) {
            if (!Object.prototype.hasOwnProperty.call(workingFiles, tName) || tName === sourceName) continue;
            capturePreImage(tName);
            const tDoc = parseMarkdownDocument(workingFiles[tName], tName);
            tDoc.meta.links = normalizeStringList([...tDoc.meta.links, sourceStem]);
            workingFiles[tName] = serializeMarkdownDocument(tDoc);
        }
    }

    applied.push({
        action: 'LINK',
        source: sourceName,
        targets: targetNames,
        bidirectional,
        summary: `LINK ${sourceName} ↔ ${targetNames.join(', ')}`,
    });
}

function applyArchive(op, workingFiles, capturePreImage, applied) {
    const fileName = sanitizeFileName(op.file || op.source || op.target);
    if (!fileName || !Object.prototype.hasOwnProperty.call(workingFiles, fileName)) {
        throw new Error(`ARCHIVE target not found: ${op.file || op.source}`);
    }
    const doc = parseMarkdownDocument(workingFiles[fileName], fileName);
    const nextArchived = op.archived !== undefined ? Boolean(op.archived) : true;
    if (doc.meta.archived === nextArchived) return;

    capturePreImage(fileName);
    doc.meta.archived = nextArchived;
    workingFiles[fileName] = serializeMarkdownDocument(doc);
    applied.push({
        action: 'ARCHIVE',
        file: fileName,
        archived: nextArchived,
        summary: `${nextArchived ? 'ARCHIVE' : 'UNARCHIVE'} ${fileName}`,
    });
}

function normalizeIncomingBlocks(raw) {
    if (!raw) return [];
    if (typeof raw === 'string') {
        const trimmed = raw.trim();
        return trimmed ? [{ text: trimmed, hooks: [], links: [] }] : [];
    }
    if (Array.isArray(raw)) {
        return raw
            .map(item => {
                if (typeof item === 'string') return { text: item.trim(), hooks: [], links: [] };
                if (item && typeof item === 'object') {
                    return {
                        text: String(item.text ?? item.content ?? '').trim(),
                        hooks: normalizeStringList(item.hooks || []),
                        links: normalizeStringList(item.links || []),
                    };
                }
                return null;
            })
            .filter(b => b && b.text);
    }
    return [];
}

// ============================================================================
// TWO-STAGE BACKGROUND CURATOR: DECISION-2 GATE -> ARCHIVIST PLANNER
// ============================================================================

/**
 * Upsert or create `_story_state.md` (`kind: anchor`) directly from a plain state summary object/string.
 */
export function buildStoryStateOperation(stateSummaryText) {
    const clean = String(stateSummaryText ?? '').trim();
    if (!clean) return null;
    return {
        action: 'CREATE',
        file: STORY_STATE_FILE,
        title: 'Текущее состояние сцены',
        kind: 'anchor',
        hooks: [],
        blocks: [{ text: clean }],
    };
}

/**
 * Stage A: 5-Detector Gemini Decision-2 Importance Radar (single parallel prefill pass, `0` output tokens).
 * Evaluates recent dialogue against:
 *   1. `q_plot_event`   — plot twist, quest/goal progress, promise, agreement, consequence
 *   2. `q_char_reveal`  — character secret, backstory, trauma, phobia, core preference, lore
 *   3. `q_state_shift`  — relationship shift, contradiction/update of an existing fact, injury, item gained/lost, location move
 *   4. `q_scene_ended`  — completed scene, timeskip, sleep/morning transition, departure to a new place
 *   5. `q_already_known`— guard against re-recording facts already present in the static card or active recalled memories
 *   + optional `should_reorganize` when files grow past `minBlocksForSplit` or overlap.
 *
 * Stage B: ONLY if the radar triggers (or `forceRun` / `updateSceneAnchor`), invoke the Archivist LLM
 * to emit a structured JSON plan (`CREATE`, `UPDATE`, `SPLIT`, `MERGE`, `MOVE`, `LINK`, `ARCHIVE`, `SKIP`)
 * plus optional `storyState` continuity anchor (`_story_state.md`).
 */
export async function runMemoryCurator({
    recentMessages = [],
    knownCardInfo = '',
    activeInjectedMemories = [],
    filesMap = {},
    turnNumber = 1,
    guardState = {},
    config = {},
    decisionSlot = {},
    archivistSlot = {},
    transport = {},
    forceRun = false,
    updateSceneAnchor = false,
}) {
    const cfg = { ...DEFAULT_ORGANIZER_CONFIG, ...config };
    const excerpt = recentMessages
        .filter(m => m && typeof m.text === 'string' && m.text.trim())
        .map(m => `${m.name || m.role || 'Speaker'}: ${m.text.trim()}`)
        .join('\n\n');

    if (!excerpt && !forceRun) {
        return { skipped: true, reason: 'empty-excerpt', filesMap, guardState };
    }

    const parsedDocs = Object.entries(filesMap).map(([name, raw]) => parseMarkdownDocument(raw, name));
    const fileOverview = parsedDocs.length
        ? parsedDocs
            .map(d => `- ${d.fileName} [kind=${d.meta.kind}, archived=${d.meta.archived}, blocks=${d.blocks.length}, hooks=${d.meta.hooks.join('/') || '-'}]: "${d.title}"`)
            .join('\n')
        : '(no memory files yet)';

    const activeMemorySnippet = Array.isArray(activeInjectedMemories) && activeInjectedMemories.length > 0
        ? activeInjectedMemories.map(b => `- [${b.fileName}#${b.id}]: ${String(b.text || '').trim()}`).join('\n')
        : '(none recalled in this scene)';

    const currentAnchorDoc = parsedDocs.find(d => d.meta.kind === 'anchor' || d.fileName.toLowerCase() === STORY_STATE_FILE);
    const currentAnchorText = currentAnchorDoc?.blocks?.[0]?.text || '';

    const splitCandidates = parsedDocs.filter(
        d => !d.meta.archived && d.meta.kind !== 'index' && d.meta.kind !== 'anchor' && d.blocks.length >= cfg.minBlocksForSplit,
    );

    let shouldWrite = forceRun || updateSceneAnchor;
    let shouldReorg = forceRun && splitCandidates.length > 0;
    let sceneBoundaryDetected = false;
    let triggeredCategories = [];
    let gateReport = null;

    if (!forceRun && decisionSlot?.enabled !== false) {
        const questions = [
            {
                name: 'q_plot_event',
                type: 'yesno',
                instructions: 'Did a meaningful plot event, decision, promise, oath, quest milestone, conflict, or lasting consequence occur in the recent roleplay messages?',
                trueDescription: 'A concrete event, agreement, conflict, discovery, or consequence happened that future scenes must remember.',
                falseDescription: 'Only momentary action choreography, small talk, or filler.',
            },
            {
                name: 'q_char_reveal',
                type: 'yesno',
                instructions: 'Did a character reveal a durable personal fact, backstory detail, childhood trauma, fear, secret, habit, motivation, or world-building lore NOT already stated in KNOWN CARD / ACTIVE MEMORIES?',
                trueDescription: 'A new durable trait, secret, trauma, preference, or world lore was revealed.',
                falseDescription: 'No new character backstory/lore, or only repeating already known card facts.',
            },
            {
                name: 'q_state_shift',
                type: 'yesno',
                instructions: 'Did relationships, trust/affection, physical condition/injuries, important items/inventory, or an previously recorded memory fact CHANGE or get contradicted/updated?',
                trueDescription: 'Trust/relationship shifted, an item was gained/broken/lost, someone was hurt/healed, or an old fact changed.',
                falseDescription: 'Relationships, items, health, and prior facts remain unchanged.',
            },
            {
                name: 'q_scene_ended',
                type: 'yesno',
                instructions: 'Did the current scene conclude, transition to a new location, or experience a time skip (e.g., going to sleep, next morning, leaving the area, finishing an encounter)?',
                trueDescription: 'A scene boundary, location change, or time skip occurred.',
                falseDescription: 'The exact same conversation/moment is still ongoing in the same spot.',
            },
            {
                name: 'q_already_known',
                type: 'yesno',
                instructions: 'Are ALL noteworthy details in the recent excerpt ALREADY explicitly documented in KNOWN CARD INFO or ACTIVE SCENE MEMORIES without any new twist or state change?',
                trueDescription: 'Everything of note is purely a repetition of facts already in KNOWN CARD INFO or ACTIVE SCENE MEMORIES.',
                falseDescription: 'There is genuinely new information, a state change, or nothing noteworthy at all.',
            },
        ];

        if (parsedDocs.filter(d => !d.meta.archived && d.meta.kind === 'memory').length >= 2 || splitCandidates.length > 0) {
            questions.push({
                name: 'should_reorganize',
                type: 'yesno',
                instructions: `Looking at the memory file inventory (files with >= ${cfg.minBlocksForSplit} blocks should be SPLIT into sub-topics; overlapping small files can be MERGEd or LINKed), does the memory library need structural organization right now?`,
                trueDescription: 'A file has >= minBlocksForSplit mixed blocks ready to SPLIT, or duplicate topic files should be MERGEd/LINKed.',
                falseDescription: 'Current file structure is clean and compact.',
            });
        }

        const cardSnippet = String(knownCardInfo || '').slice(0, 1400) || '(none)';
        const gateInput = [
            `KNOWN CARD INFO:\n${cardSnippet}`,
            `ACTIVE SCENE MEMORIES:\n${activeMemorySnippet}`,
            currentAnchorText ? `CURRENT SCENE ANCHOR:\n${currentAnchorText}` : '',
            `EXISTING MEMORY FILES:\n${fileOverview}`,
            `RECENT ROLEPLAY EXCERPT:\n${excerpt}`,
        ].filter(Boolean).join('\n\n');

        const decisionRes = await evaluateDecisions({
            input: gateInput,
            questions,
            slotConfig: decisionSlot,
            transport,
        });

        const ans = decisionRes.answers || {};
        // Backward-compat if a custom mock/test only answers `should_record`
        const legacyProb = ans.should_record?.probability ?? 0;
        const plotProb = ans.q_plot_event?.probability ?? legacyProb;
        const revealProb = ans.q_char_reveal?.probability ?? 0;
        const shiftProb = ans.q_state_shift?.probability ?? 0;
        const sceneProb = ans.q_scene_ended?.probability ?? 0;
        const knownProb = ans.q_already_known?.probability ?? 0;
        const reorgProb = ans.should_reorganize?.probability ?? 0;

        if (plotProb >= cfg.writeGateThreshold) triggeredCategories.push('plot_event');
        if (revealProb >= cfg.writeGateThreshold) triggeredCategories.push('character_reveal');
        if (shiftProb >= cfg.writeGateThreshold) triggeredCategories.push('state_or_relationship_shift');
        if (sceneProb >= cfg.writeGateThreshold) {
            triggeredCategories.push('scene_transition');
            sceneBoundaryDetected = true;
        }

        const maxSignalProb = Math.max(plotProb, revealProb, shiftProb, sceneProb, legacyProb);
        const isPureDuplicate = knownProb >= cfg.duplicateGateThreshold
            && shiftProb < cfg.writeGateThreshold
            && sceneProb < cfg.writeGateThreshold;

        shouldWrite = updateSceneAnchor || (maxSignalProb >= cfg.writeGateThreshold && !isPureDuplicate);
        shouldReorg = reorgProb >= cfg.reorgGateThreshold;

        gateReport = {
            recordProbability: Number(maxSignalProb.toFixed(4)),
            reorganizeProbability: Number(reorgProb.toFixed(4)),
            detectors: {
                plotEvent: Number(plotProb.toFixed(4)),
                charReveal: Number(revealProb.toFixed(4)),
                stateShift: Number(shiftProb.toFixed(4)),
                sceneEnded: Number(sceneProb.toFixed(4)),
                alreadyKnown: Number(knownProb.toFixed(4)),
            },
            triggeredCategories,
            sceneBoundaryDetected,
            suppressedAsDuplicate: isPureDuplicate && maxSignalProb >= cfg.writeGateThreshold,
        };

        if (!shouldWrite && !shouldReorg) {
            return {
                skipped: true,
                reason: gateReport.suppressedAsDuplicate ? 'decision-duplicate-skip' : 'decision-gate-skip',
                gateReport,
                sceneBoundaryDetected: false,
                filesMap,
                guardState,
            };
        }
    }

    // Build detailed view of files with numbered + ID'd blocks for the Archivist planner
    const detailedCatalog = parsedDocs
        .filter(d => !d.meta.archived && d.meta.kind !== 'anchor')
        .map(d => {
            const blockLines = d.blocks
                .map((b, i) => `  [${i + 1} | id=${b.id}] (hooks: ${b.hooks.join(', ') || 'none'}): ${b.text.replace(/\n+/g, ' / ')}`)
                .join('\n');
            return `FILE: ${d.fileName} (title: "${d.title}", kind: ${d.meta.kind}, hooks: [${d.meta.hooks.join(', ')}], links: [${d.meta.links.join(', ')}])\n${blockLines || '  (empty)'}`;
        })
        .join('\n\n');

    const needAnchorRefresh = Boolean(updateSceneAnchor || sceneBoundaryDetected || currentAnchorDoc);

    const archivistSystem = `You are Sillymory's Memory Archivist for long-form roleplay.
You maintain a self-organizing Markdown knowledge graph (like Obsidian) by returning ONLY a valid JSON object:
{"operations": [ ... ]${needAnchorRefresh ? ', "storyState": "..."' : ''}}.

ALLOWED OPERATIONS:
1. CREATE: {"action": "CREATE", "file": "topic_name.md", "title": "Human Title", "hooks": ["Name", "Keyword"], "links": ["other_topic"], "blocks": [{"text": "Distilled durable fact in the RP's language (1-3 concise sentences).", "hooks": ["specific trigger"]}]}
2. UPDATE: {"action": "UPDATE", "file": "existing.md", "hooks": ["optional new hook"], "blocks": [{"text": "New distilled fact to append", "hooks": ["trigger"]}], "replaceBlocks": [{"id": "b_xxxx", "text": "Updated fact superseding old/contradicted state"}]}
3. SPLIT (when a file has >= ${cfg.minBlocksForSplit} blocks covering distinct subtopics — DO NOT rewrite block text, distribute ALL block IDs or 1-based numbers across 2+ new files; Sillymory will copy original text verbatim and turn source into a [[wiki-link]] navigation index!):
   {"action": "SPLIT", "source": "alice.md", "targets": [{"file": "alice_childhood.md", "title": "Alice — Childhood", "hooks": ["Алиса"], "blocks": [1, 3]}, {"file": "alice_fears.md", "title": "Alice — Fears", "hooks": ["Алиса", "озеро"], "blocks": [2, 4]}]}
   CRITICAL FOR SPLIT: Every single block ID/number from source MUST be included in exactly one target! Never omit any block!
4. MERGE: {"action": "MERGE", "sources": ["file_a.md", "file_b.md"], "target": "combined.md", "title": "Combined Title"}
5. MOVE: {"action": "MOVE", "source": "from.md", "target": "to.md", "blocks": ["b_xxxx"]}
6. LINK: {"action": "LINK", "source": "file_a.md", "targets": ["file_b.md"], "bidirectional": true}
7. ARCHIVE: {"action": "ARCHIVE", "file": "obsolete.md"}
8. SKIP: {"action": "SKIP"}

RULES:
- Distill only lasting facts, traumas, promises, relationship shifts, inventory/state changes, and lore. Skip transient dialogue fluff.
- When an old fact changes (e.g. broken item, healed injury, changed trust), use UPDATE with "replaceBlocks" on that block's ID so memory stays accurate instead of contradictory!
- Do NOT duplicate static character card facts listed under ALREADY KNOWN.
- Write all block texts (and storyState) in the SAME language as the roleplay dialogue so semantic retrieval & injection match naturally.
- Include useful hooks (character names, unique items, places) on files/blocks, while keeping facts self-contained so semantic embeddings also catch keyword-less scenes.${needAnchorRefresh ? `
- ALSO include top-level "storyState" (2-4 ultra-compact lines in the RP's language, max 450 chars): current location/time, who is present, active goal/situation right now, and the last completed arc milestone. This anchor keeps continuity intact when older chat messages are hidden!` : ''}
- Output strictly raw JSON.`;

    const radarHint = triggeredCategories.length > 0
        ? `Decision-2 Importance Radar signals: [${triggeredCategories.join(', ')}].`
        : 'Manual / forced harvest pass: extract all durable facts and current scene state from this excerpt.';

    const archivistPrompt = `ALREADY KNOWN STATIC CARD / PERSONA (do not re-record):
${knownCardInfo || '(none)'}

${currentAnchorText ? `PREVIOUS SCENE CONTINUITY ANCHOR (_story_state.md):\n${currentAnchorText}\n\n` : ''}CURRENT MEMORY LIBRARY:
${detailedCatalog || '(empty — create initial .md files as needed)'}

ROLEPLAY EXCERPT TO CURATE:
"""
${excerpt}
"""

${radarHint}
Tasks triggered: record_new_facts=${shouldWrite}, structural_reorg=${shouldReorg}, refresh_scene_anchor=${needAnchorRefresh}.
Return JSON {"operations": [...]${needAnchorRefresh ? ', "storyState": "..."' : ''}}.`;

    const llmOutput = await generateArchivistText({
        system: archivistSystem,
        prompt: archivistPrompt,
        slotConfig: archivistSlot,
        transport,
    });

    const parsedPlan = extractJsonObject(llmOutput);
    const ops = Array.isArray(parsedPlan?.operations)
        ? [...parsedPlan.operations]
        : parsedPlan?.action
            ? [parsedPlan]
            : [];

    if (typeof parsedPlan?.storyState === 'string' && parsedPlan.storyState.trim()) {
        const anchorOp = buildStoryStateOperation(parsedPlan.storyState.trim());
        if (anchorOp) ops.push(anchorOp);
    }

    if (ops.length === 0) {
        ops.push({ action: 'SKIP' });
    }

    const execResult = applyMemoryOperations({
        operations: ops,
        filesMap,
        turnNumber,
        guardState,
        config: cfg,
    });

    return {
        skipped: false,
        gateReport,
        sceneBoundaryDetected,
        rawPlan: ops,
        ...execResult,
    };
}
