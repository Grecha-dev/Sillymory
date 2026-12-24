/**
 * Sillymory — Markdown memory document & block parser/serializer.
 * Pure ESM, zero DOM or Node-only dependencies (works in Browser, Node, and tests).
 *
 * Format of a memory Markdown file:
 * ---
 * title: Alice
 * hooks: [Алиса, Alice, серебряный кулон]
 * links: [alice_fears, harbor_incident]
 * archived: false
 * kind: memory
 * ---
 * # Alice
 *
 * <!-- sm:block id=b_7f2c9a10 hooks="озеро, пирс, плавать" links="harbor_incident" -->
 * В детстве Алиса едва не утонула в озере, с тех пор панически боится глубокой воды.
 *
 * <!-- sm:block id=b_91de04ab -->
 * Носит на шее треснувший серебряный кулон матери.
 *
 * Plain human-written Markdown without frontmatter or `<!-- sm:block ... -->` markers
 * is automatically parsed into clean blocks (by `##` sections or double-newline paragraphs)
 * and assigned deterministic / stable block IDs on normalization.
 */

const BLOCK_COMMENT_RE = /^<!--\s*sm:block\s+([^>]*?)-->\s*$/i;
const WIKI_LINK_RE = /\[\[([^\]|#]+)(?:[|#][^\]]*)?\]\]/g;

/** FNV-1a 32-bit hex hash — fast, deterministic, works synchronously in Browser & Node. */
export function fnv1aHex(input) {
    const str = String(input ?? '');
    let hash = 0x811c9dc5;
    for (let i = 0; i < str.length; i++) {
        hash ^= str.charCodeAt(i);
        hash = Math.imul(hash, 0x01000193);
    }
    return (hash >>> 0).toString(16).padStart(8, '0');
}

/** Content fingerprint combining length + dual-seed FNV-1a (64-bit effective). */
export function contentHash(text) {
    const norm = String(text ?? '').replace(/\r\n/g, '\n').trim();
    const h1 = fnv1aHex(norm);
    const h2 = fnv1aHex(`sillymory:${norm.length}:${norm}`);
    return `${h1}${h2}`;
}

/** Generate a stable block ID (`b_<8hex>`) avoiding collisions with `existingIds`. */
export function makeBlockId(seedText, existingIds = new Set()) {
    let salt = 0;
    while (true) {
        const candidate = `b_${fnv1aHex(`${salt}:${seedText}`)}`;
        if (!existingIds.has(candidate)) {
            existingIds.add(candidate);
            return candidate;
        }
        salt += 1;
    }
}

/** Normalize a memory filename: clean `.md` basename without path traversal. */
export function sanitizeFileName(rawName) {
    if (typeof rawName !== 'string') return null;
    let trimmed = rawName.trim().replace(/\\/g, '/').split('/').pop() || '';
    if (!trimmed) return null;
    if (!trimmed.toLowerCase().endsWith('.md')) trimmed += '.md';
    const stem = trimmed.slice(0, -3).replace(/[^\p{L}\p{N} _().\-]/gu, '_').trim();
    if (!stem || stem === '.' || stem === '..' || stem.includes('..')) return null;
    return `${stem.slice(0, 80)}.md`;
}

/** Strip `.md` extension for `[[wiki-link]]` targets. */
export function toWikiStem(fileName) {
    const clean = sanitizeFileName(fileName);
    return clean ? clean.slice(0, -3) : String(rawStem(fileName));
}

function rawStem(s) {
    return String(s ?? '').trim().replace(/\.md$/i, '');
}

/** Parse comma-separated or array list of hooks/links, deduplicating case-insensitively. */
export function normalizeStringList(items) {
    const raw = Array.isArray(items)
        ? items
        : typeof items === 'string'
            ? items.split(',')
            : [];
    const seen = new Set();
    const out = [];
    for (const item of raw) {
        const clean = String(item ?? '').trim().replace(/^["'\[\]]+|["'\[\]]+$/g, '').trim();
        if (!clean) continue;
        const key = clean.toLowerCase();
        if (seen.has(key)) continue;
        seen.add(key);
        out.push(clean);
    }
    return out;
}

/** Extract all `[[target]]` wiki-links from Markdown text as normalized stems. */
export function extractWikiLinks(text) {
    const found = [];
    const str = String(text ?? '');
    WIKI_LINK_RE.lastIndex = 0;
    let match;
    while ((match = WIKI_LINK_RE.exec(str)) !== null) {
        const stem = rawStem(match[1]);
        if (stem) found.push(stem);
    }
    return normalizeStringList(found);
}

/** Minimal YAML frontmatter parser for Sillymory metadata. */
export function parseFrontmatter(rawMarkdown) {
    const normalized = String(rawMarkdown ?? '').replace(/\r\n/g, '\n');
    if (!normalized.startsWith('---\n')) {
        return { meta: defaultMeta(), body: normalized, hasFrontmatter: false };
    }
    const endIdx = normalized.indexOf('\n---\n', 4);
    const endEof = endIdx === -1 && normalized.endsWith('\n---') ? normalized.length - 4 : endIdx;
    if (endEof === -1) {
        return { meta: defaultMeta(), body: normalized, hasFrontmatter: false };
    }

    const yamlBlock = normalized.slice(4, endEof);
    const body = normalized.slice(endIdx === -1 ? normalized.length : endIdx + 5);
    const meta = defaultMeta();

    for (const rawLine of yamlBlock.split('\n')) {
        const line = rawLine.trim();
        if (!line || line.startsWith('#')) continue;
        const colon = line.indexOf(':');
        if (colon <= 0) continue;
        const key = line.slice(0, colon).trim().toLowerCase();
        const val = line.slice(colon + 1).trim();

        if (key === 'title') {
            meta.title = unquote(val);
        } else if (key === 'hooks') {
            meta.hooks = parseYamlList(val);
        } else if (key === 'links') {
            meta.links = parseYamlList(val).map(rawStem);
        } else if (key === 'archived') {
            meta.archived = /^true|yes|1$/i.test(val);
        } else if (key === 'kind') {
            meta.kind = unquote(val) || 'memory';
        } else if (key === 'updated') {
            meta.updated = unquote(val);
        }
    }
    return { meta, body, hasFrontmatter: true };
}

function defaultMeta() {
    return {
        title: '',
        hooks: [],
        links: [],
        archived: false,
        kind: 'memory', // 'memory' | 'index'
        updated: '',
    };
}

function unquote(val) {
    const s = String(val ?? '').trim();
    if ((s.startsWith('"') && s.endsWith('"')) || (s.startsWith("'") && s.endsWith("'"))) {
        return s.slice(1, -1).replace(/\\"/g, '"');
    }
    return s;
}

function parseYamlList(val) {
    const s = String(val ?? '').trim();
    if (!s || s === '[]') return [];
    const inner = s.startsWith('[') && s.endsWith(']') ? s.slice(1, -1) : s;
    const parts = [];
    let current = '';
    let quote = null;
    for (let i = 0; i < inner.length; i++) {
        const ch = inner[i];
        if (quote) {
            if (ch === quote && inner[i - 1] !== '\\') quote = null;
            else current += ch;
        } else if (ch === '"' || ch === "'") {
            quote = ch;
        } else if (ch === ',') {
            parts.push(current);
            current = '';
        } else {
            current += ch;
        }
    }
    if (current.trim()) parts.push(current);
    return normalizeStringList(parts);
}

function parseBlockAttributes(attrStr) {
    const attrs = { id: '', hooks: [], links: [] };
    const re = /([a-zA-Z0-9_-]+)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))/g;
    let m;
    while ((m = re.exec(attrStr)) !== null) {
        const key = m[1].toLowerCase();
        const val = m[2] ?? m[3] ?? m[4] ?? '';
        if (key === 'id') attrs.id = val.trim();
        else if (key === 'hooks') attrs.hooks = normalizeStringList(val);
        else if (key === 'links') attrs.links = normalizeStringList(val).map(rawStem);
    }
    return attrs;
}

/**
 * Split plain unmarked Markdown into semantic chunks:
 * - If `##` headings exist, each `##` section is a block.
 * - Otherwise, each double-newline paragraph (or contiguous bullet group) is a block.
 */
export function splitUnmarkedMarkdown(bodyText) {
    const lines = String(bodyText ?? '').replace(/\r\n/g, '\n').split('\n');
    let title = '';
    let startIdx = 0;

    while (startIdx < lines.length && !lines[startIdx].trim()) startIdx++;
    if (startIdx < lines.length && /^#\s+/.test(lines[startIdx].trim())) {
        title = lines[startIdx].trim().replace(/^#\s+/, '').trim();
        startIdx++;
    }

    const rest = lines.slice(startIdx).join('\n').trim();
    if (!rest) return { title, chunks: [] };

    // Check if there are ## sections
    if (/^##\s+/m.test(rest)) {
        const sections = [];
        let buf = [];
        for (const line of rest.split('\n')) {
            if (/^##\s+/.test(line) && buf.length > 0) {
                const text = buf.join('\n').trim();
                if (text) sections.push(text);
                buf = [line];
            } else {
                buf.push(line);
            }
        }
        const tail = buf.join('\n').trim();
        if (tail) sections.push(tail);
        return { title, chunks: sections };
    }

    // Paragraph splitting by blank lines
    const chunks = rest
        .split(/\n{2,}/)
        .map(p => p.trim())
        .filter(Boolean);
    return { title, chunks };
}

/**
 * Parse a Markdown file into structured metadata + blocks with stable IDs and hashes.
 *
 * @param {string} rawMarkdown
 * @param {string} [fileName]
 * @returns {{
 *   fileName: string,
 *   title: string,
 *   meta: { title: string, hooks: string[], links: string[], archived: boolean, kind: string, updated: string },
 *   blocks: Array<{ id: string, text: string, hooks: string[], links: string[], hash: string }>,
 *   fileHash: string,
 * }}
 */
export function parseMarkdownDocument(rawMarkdown, fileName = 'memory.md') {
    const cleanFile = sanitizeFileName(fileName) || 'memory.md';
    const { meta, body } = parseFrontmatter(rawMarkdown);
    const lines = body.split('\n');

    const hasExplicitMarkers = lines.some(line => BLOCK_COMMENT_RE.test(line.trim()));
    const usedIds = new Set();
    const blocks = [];
    let detectedH1 = '';

    if (hasExplicitMarkers) {
        let currentAttrs = null;
        let currentLines = [];
        let preambleLines = [];

        const flushBlock = () => {
            const text = currentLines.join('\n').trim();
            if (text) {
                let id = currentAttrs?.id || '';
                if (!id || usedIds.has(id)) {
                    id = makeBlockId(`${cleanFile}:${blocks.length}:${text}`, usedIds);
                } else {
                    usedIds.add(id);
                }
                const inlineLinks = extractWikiLinks(text);
                const links = normalizeStringList([...(currentAttrs?.links || []), ...inlineLinks]);
                const hooks = normalizeStringList(currentAttrs?.hooks || []);
                blocks.push({
                    id,
                    text,
                    hooks,
                    links,
                    hash: contentHash(text),
                });
            }
            currentAttrs = null;
            currentLines = [];
        };

        for (const line of lines) {
            const m = BLOCK_COMMENT_RE.exec(line.trim());
            if (m) {
                if (currentAttrs !== null) flushBlock();
                currentAttrs = parseBlockAttributes(m[1]);
                continue;
            }
            if (currentAttrs === null) {
                if (!detectedH1 && /^#\s+/.test(line.trim())) {
                    detectedH1 = line.trim().replace(/^#\s+/, '').trim();
                } else {
                    preambleLines.push(line);
                }
            } else {
                currentLines.push(line);
            }
        }
        if (currentAttrs !== null) flushBlock();

        // Preserve any non-empty preamble written above the first block marker!
        const preambleText = preambleLines.join('\n').trim();
        if (preambleText) {
            const preSplit = splitUnmarkedMarkdown(preambleText);
            const preBlocks = preSplit.chunks.map((chunk, idx) => {
                const id = makeBlockId(`${cleanFile}:pre:${idx}:${chunk}`, usedIds);
                return {
                    id,
                    text: chunk,
                    hooks: [],
                    links: extractWikiLinks(chunk),
                    hash: contentHash(chunk),
                };
            });
            blocks.unshift(...preBlocks);
        }
    } else {
        const split = splitUnmarkedMarkdown(body);
        detectedH1 = split.title;
        for (let i = 0; i < split.chunks.length; i++) {
            const text = split.chunks[i];
            const id = makeBlockId(`${cleanFile}:${i}:${text}`, usedIds);
            blocks.push({
                id,
                text,
                hooks: [],
                links: extractWikiLinks(text),
                hash: contentHash(text),
            });
        }
    }

    const fallbackTitle = cleanFile.replace(/\.md$/i, '').replace(/[_-]+/g, ' ');
    const title = meta.title || detectedH1 || fallbackTitle;
    const allBlockLinks = blocks.flatMap(b => b.links);
    const mergedLinks = normalizeStringList([...meta.links, ...allBlockLinks]);

    // Auto-detect navigation index files if every block is purely wiki-links
    const isNavOnly = meta.kind === 'index' || (
        blocks.length > 0 &&
        blocks.every(b => b.text.split('\n').every(l => /^\s*(?:[-*]\s*)?\[\[[^\]]+\]\]\s*(?:—.*|-.*)?$/.test(l.trim())))
    );

    const normalizedMeta = {
        ...meta,
        title,
        hooks: normalizeStringList(meta.hooks),
        links: mergedLinks,
        kind: isNavOnly ? 'index' : (meta.kind === 'anchor' ? 'anchor' : (meta.kind || 'memory')),
    };

    return {
        fileName: cleanFile,
        title,
        meta: normalizedMeta,
        blocks,
        fileHash: contentHash(rawMarkdown),
    };
}

function formatYamlArray(arr) {
    const clean = normalizeStringList(arr);
    if (!clean.length) return '[]';
    return `[${clean.map(item => (/[,:\[\]"'#]/.test(item) ? `"${item.replace(/"/g, '\\"')}"` : item)).join(', ')}]`;
}

/**
 * Serialize a structured memory document back into clean, human-editable Markdown
 * with YAML frontmatter and `<!-- sm:block id=... -->` anchors.
 */
export function serializeMarkdownDocument(doc) {
    const cleanFile = sanitizeFileName(doc?.fileName || 'memory.md') || 'memory.md';
    const title = String(doc?.title || doc?.meta?.title || cleanFile.replace(/\.md$/i, '')).trim();
    const hooks = normalizeStringList(doc?.meta?.hooks || []);
    const blockLinks = (doc?.blocks || []).flatMap(b => [
        ...(b.links || []),
        ...extractWikiLinks(b.text || ''),
    ]);
    const links = normalizeStringList([...(doc?.meta?.links || []), ...blockLinks]);
    const archived = Boolean(doc?.meta?.archived);
    const kind = doc?.meta?.kind === 'index'
        ? 'index'
        : doc?.meta?.kind === 'anchor'
            ? 'anchor'
            : 'memory';

    const fmLines = [
        '---',
        `title: "${title.replace(/"/g, '\\"')}"`,
        `hooks: ${formatYamlArray(hooks)}`,
        `links: ${formatYamlArray(links)}`,
        `kind: ${kind}`,
    ];
    if (archived) fmLines.push('archived: true');
    fmLines.push('---', '', `# ${title}`, '');

    const usedIds = new Set();
    const bodyParts = [];

    for (let i = 0; i < (doc?.blocks || []).length; i++) {
        const block = doc.blocks[i];
        const text = String(block?.text ?? '').replace(/\r\n/g, '\n').trim();
        if (!text) continue;
        let id = String(block?.id ?? '').trim();
        if (!id || usedIds.has(id)) {
            id = makeBlockId(`${cleanFile}:${i}:${text}`, usedIds);
        } else {
            usedIds.add(id);
        }
        const bHooks = normalizeStringList(block?.hooks || []);
        const bLinks = normalizeStringList(block?.links || []).filter(
            l => !extractWikiLinks(text).map(x => x.toLowerCase()).includes(l.toLowerCase()),
        );

        let attr = `id=${id}`;
        if (bHooks.length) attr += ` hooks="${bHooks.join(', ').replace(/"/g, "'")}"`;
        if (bLinks.length) attr += ` links="${bLinks.join(', ').replace(/"/g, "'")}"`;

        bodyParts.push(`<!-- sm:block ${attr} -->\n${text}`);
    }

    return fmLines.join('\n') + bodyParts.join('\n\n') + '\n';
}

/** Normalize raw Markdown text so every block gets a persisted stable ID. */
export function normalizeMarkdownText(rawMarkdown, fileName = 'memory.md') {
    const parsed = parseMarkdownDocument(rawMarkdown, fileName);
    return serializeMarkdownDocument(parsed);
}

/** Build a short 1-line summary of a block for Decision prompts and UI lists. */
export function summarizeBlock(block, docTitle = '', maxLen = 220) {
    const clean = String(block?.text ?? '')
        .replace(/\s+/g, ' ')
        .trim();
    const prefix = docTitle ? `[${docTitle}] ` : '';
    const full = `${prefix}${clean}`;
    return full.length > maxLen ? `${full.slice(0, maxLen - 1)}…` : full;
}
