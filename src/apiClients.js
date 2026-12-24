/**
 * Sillymory — Multi-protocol API Clients for:
 *  1. Decision Slot:
 *     - `openai_decisions`: OpenAI-compatible `POST {baseUrl}/decisions` (`predicate`, `choice`, `score`)
 *     - `google_decisions`: Google Native `POST {baseUrl}/decisions` (`noul`, `choice`, `score`)
 *     - `openai_chat`:      OpenAI Chat Completions JSON fallback (`POST {baseUrl}/chat/completions`)
 *  2. Embedding Slot:
 *     - `openai_embeddings`: OpenAI-compatible `POST {baseUrl}/embeddings`
 *     - `google_embeddings`: Google Native `POST {baseUrl}/models/{model}:embedContent` / `:batchEmbedContents`
 *  3. Archivist / Scribe Slot:
 *     - `openai_chat`:       OpenAI-compatible `POST {baseUrl}/chat/completions`
 *     - `google_generate`:   Google Native `POST {baseUrl}/models/{model}:generateContent`
 *     - `st_quiet`:          SillyTavern active/profile connection callback
 *
 * When the Sillymory server plugin is active, outbound HTTP calls can be proxied through
 * `/api/plugins/sillymory/proxy` to avoid browser CORS restrictions and support ST `secrets.json`.
 */

function trimSlash(url) {
    return String(url ?? '').trim().replace(/\/+$/, '');
}

function buildAuthHeaders(slotConfig, mode = 'bearer') {
    const headers = { 'Content-Type': 'application/json' };
    const apiKey = String(slotConfig?.apiKey ?? '').trim();
    if (apiKey) {
        if (mode === 'google' && !slotConfig?.useBearerForGoogle) {
            headers['x-goog-api-key'] = apiKey;
        } else {
            headers['Authorization'] = `Bearer ${apiKey}`;
        }
    }
    return headers;
}

/**
 * Execute an HTTP JSON request either directly (`fetchImpl`) or via server plugin proxy (`proxyCall`).
 */
export async function executeHttpJson({
    url,
    method = 'POST',
    headers = {},
    body = undefined,
    slotConfig = {},
    transport = {},
    timeoutMs = 45000,
}) {
    const fetchImpl = transport.fetchImpl || globalThis.fetch;
    if (transport.useServerProxy && typeof transport.serverProxy === 'function') {
        const isGoogleProto = Boolean(
            headers['x-goog-api-key']
            || (String(slotConfig?.protocol || '').startsWith('google_') && !slotConfig?.useBearerForGoogle),
        );
        return transport.serverProxy({
            url,
            method,
            headers,
            body,
            secretId: slotConfig?.secretId || '',
            secretKeyId: slotConfig?.secretKeyId || '',
            authMode: isGoogleProto ? 'google' : 'bearer',
            timeoutMs,
        });
    }

    if (typeof fetchImpl !== 'function') {
        throw new Error('No fetch implementation available');
    }

    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
        const res = await fetchImpl(url, {
            method,
            headers,
            body: body !== undefined ? JSON.stringify(body) : undefined,
            signal: controller.signal,
        });
        const raw = await res.text();
        let data = null;
        try {
            data = raw ? JSON.parse(raw) : null;
        } catch {
            /* keep raw */
        }
        if (!res.ok) {
            const errMsg = data?.error?.message || data?.error || raw.slice(0, 320) || res.statusText;
            const err = new Error(`HTTP ${res.status} (${url}): ${errMsg}`);
            err.status = res.status;
            err.payload = data;
            throw err;
        }
        return data;
    } finally {
        clearTimeout(timer);
    }
}

/**
 * Unified Decision request schema used internally by Sillymory:
 *
 * `input`: string (shared context: recent scene + candidate snippets or file stats)
 * `questions`: Array<
 *   | { name: string, type: 'yesno', instructions: string, trueDescription?: string, falseDescription?: string }
 *   | { name: string, type: 'choice', instructions: string, options: Record<string, string> }
 *   | { name: string, type: 'score', instructions: string, levels: string[] }
 * >
 *
 * Normalized return value:
 * `{ answers: Record<string, { type: 'yesno'|'choice'|'score', probability?: number, choice?: string, probabilities?: Record<string, number>, score?: number, confidence?: number }>, usage?: object, raw?: any }`
 */
export async function evaluateDecisions({ input, questions, slotConfig, transport = {} }) {
    if (!Array.isArray(questions) || questions.length === 0) {
        return { answers: {}, usage: { input_tokens: 0, output_tokens: 0 } };
    }

    const protocol = slotConfig?.protocol || 'openai_decisions';
    const baseUrl = trimSlash(slotConfig?.baseUrl || 'https://api.openai.com/v1');
    const model = String(slotConfig?.model || 'gemini-decision-2').trim();

    if (protocol === 'openai_decisions') {
        try {
            return await callOpenAIDecisions({ baseUrl, model, input, questions, slotConfig, transport });
        } catch (err) {
            // Auto-fallback: if a proxy serves Google native schema on `/decisions` or `/v1beta/decisions`
            if (slotConfig?.autoFallbackProtocol !== false && (err.status === 400 || err.status === 404 || err.status === 422)) {
                return await callGoogleDecisions({ baseUrl, model, input, questions, slotConfig, transport });
            }
            throw err;
        }
    }

    if (protocol === 'google_decisions') {
        return callGoogleDecisions({ baseUrl, model, input, questions, slotConfig, transport });
    }

    if (protocol === 'openai_chat') {
        return callChatCompletionDecisionsFallback({ baseUrl, model, input, questions, slotConfig, transport });
    }

    throw new Error(`Unsupported Decision protocol: ${protocol}`);
}

async function callOpenAIDecisions({ baseUrl, model, input, questions, slotConfig, transport }) {
    const url = baseUrl.endsWith('/decisions') ? baseUrl : `${baseUrl}/decisions`;
    const wireQuestions = questions.map(q => {
        if (q.type === 'yesno') {
            let instructions = q.instructions;
            if (q.trueDescription || q.falseDescription) {
                instructions += `\nTrue when: ${q.trueDescription || 'applicable'}. False when: ${q.falseDescription || 'not applicable'}.`;
            }
            return {
                type: 'predicate',
                name: q.name,
                instructions,
            };
        }
        if (q.type === 'choice') {
            return {
                type: 'choice',
                name: q.name,
                instructions: q.instructions,
                choices: Object.entries(q.options || {}).map(([value, description]) => ({
                    value,
                    description: String(description ?? ''),
                })),
            };
        }
        if (q.type === 'score') {
            return {
                type: 'score',
                name: q.name,
                instructions: q.instructions,
                levels: (q.levels || []).map(label => ({ label: String(label) })),
            };
        }
        throw new Error(`Unknown decision question type: ${q.type}`);
    });

    const data = await executeHttpJson({
        url,
        headers: buildAuthHeaders(slotConfig, 'bearer'),
        body: {
            model,
            input: String(input ?? ''),
            questions: wireQuestions,
        },
        slotConfig,
        transport,
    });

    // Normalize both OpenAI array answers AND proxies that return Google map answers!
    return normalizeDecisionResponse(data, questions);
}

async function callGoogleDecisions({ baseUrl, model, input, questions, slotConfig, transport }) {
    let url = baseUrl;
    if (!url.endsWith('/decisions')) {
        if (/\/v1(?:beta1?)?$/i.test(url)) {
            url = `${url}/decisions`;
        } else {
            url = `${url}/v1beta/decisions`;
        }
    }

    const wireQuestions = {};
    for (const q of questions) {
        if (q.type === 'yesno') {
            const entry = {
                type: 'noul',
                instructions: q.instructions,
            };
            if (q.trueDescription || q.falseDescription) {
                entry.criteria = {
                    ...(q.trueDescription ? { true_description: q.trueDescription } : {}),
                    ...(q.falseDescription ? { false_description: q.falseDescription } : {}),
                };
            }
            wireQuestions[q.name] = entry;
        } else if (q.type === 'choice') {
            wireQuestions[q.name] = {
                type: 'choice',
                instructions: q.instructions,
                criteria: { ...(q.options || {}) },
            };
        } else if (q.type === 'score') {
            wireQuestions[q.name] = {
                type: 'score',
                instructions: q.instructions,
                criteria: [...(q.levels || [])],
            };
        }
    }

    const data = await executeHttpJson({
        url,
        headers: buildAuthHeaders(slotConfig, 'google'),
        body: {
            model: model.replace(/^models\//, ''),
            input: String(input ?? ''),
            questions: wireQuestions,
        },
        slotConfig,
        transport,
    });

    return normalizeDecisionResponse(data, questions);
}

/** Normalize answers regardless of whether upstream returned OpenAI array or Google keyed object. */
export function normalizeDecisionResponse(data, questions) {
    const answers = {};
    const rawAnswers = data?.answers;

    const byName = new Map();
    if (Array.isArray(rawAnswers)) {
        rawAnswers.forEach((ans, idx) => {
            const key = ans?.name || questions[idx]?.name;
            if (key) byName.set(key, ans);
        });
    } else if (rawAnswers && typeof rawAnswers === 'object') {
        for (const [key, ans] of Object.entries(rawAnswers)) {
            byName.set(key, ans);
        }
    }

    for (const q of questions) {
        const raw = byName.get(q.name);
        if (!raw) continue;

        if (q.type === 'yesno') {
            const prob = clamp01(raw.probability ?? raw.noul ?? 0);
            const conf = clamp01(raw.confidence ?? Math.max(prob, 1 - prob));
            answers[q.name] = { type: 'yesno', probability: prob, confidence: conf };
        } else if (q.type === 'choice') {
            const probs = {};
            if (Array.isArray(raw.probabilities)) {
                for (const item of raw.probabilities) {
                    if (item?.value !== undefined) probs[item.value] = clamp01(item.probability);
                }
            } else if (raw.probabilities && typeof raw.probabilities === 'object') {
                for (const [k, v] of Object.entries(raw.probabilities)) {
                    probs[k] = clamp01(v);
                }
            }
            const topChoice = raw.choice ?? Object.entries(probs).sort((a, b) => b[1] - a[1])[0]?.[0] ?? '';
            const conf = clamp01(raw.confidence ?? probs[topChoice] ?? 0);
            answers[q.name] = { type: 'choice', choice: topChoice, probabilities: probs, confidence: conf };
        } else if (q.type === 'score') {
            const score = Number(raw.score ?? 0);
            const conf = clamp01(raw.confidence ?? 0.5);
            answers[q.name] = { type: 'score', score, confidence: conf };
        }
    }

    return {
        answers,
        usage: data?.usage || data?.usageMetadata || null,
        raw: data,
    };
}

async function callChatCompletionDecisionsFallback({ baseUrl, model, input, questions, slotConfig, transport }) {
    const schemaLines = questions.map(q => {
        if (q.type === 'yesno') {
            return `- "${q.name}": {"probability": <0.0..1.0>} — ${q.instructions}`;
        }
        if (q.type === 'choice') {
            const opts = Object.entries(q.options || {}).map(([k, d]) => `${k} (${d})`).join(' | ');
            return `- "${q.name}": {"choice": "<one of: ${Object.keys(q.options || {}).join(', ')}>", "confidence": <0.0..1.0>} — ${q.instructions} [Options: ${opts}]`;
        }
        return `- "${q.name}": {"score": <0..${(q.levels?.length || 2) - 1}>} — ${q.instructions}`;
    });

    const prompt = `Evaluate every question below over the SHARED INPUT and reply ONLY with a valid JSON object mapping each question key to its answer object.\n\nQUESTIONS:\n${schemaLines.join('\n')}\n\nSHARED INPUT:\n"""\n${input}\n"""`;

    const text = await generateArchivistText({
        system: 'You are a calibrated decision classifier. Return strictly JSON without markdown fences.',
        prompt,
        slotConfig: { ...slotConfig, protocol: 'openai_chat', baseUrl, model, temperature: 0 },
        transport,
    });

    const parsed = extractJsonObject(text) || {};
    return normalizeDecisionResponse({ answers: parsed.answers || parsed }, questions);
}

function clamp01(val) {
    const n = Number(val);
    if (!Number.isFinite(n)) return 0;
    return Math.min(1, Math.max(0, n));
}

// ============================================================================
// 2. EMBEDDINGS CLIENT
// ============================================================================

/**
 * Generate embeddings for one or multiple texts.
 *
 * @param {{
 *   texts: string[],
 *   taskType?: 'RETRIEVAL_DOCUMENT' | 'RETRIEVAL_QUERY',
 *   slotConfig: object,
 *   transport?: object,
 * }} params
 * @returns {Promise<number[][]>}
 */
export async function embedTexts({ texts, taskType = 'RETRIEVAL_DOCUMENT', slotConfig, transport = {} }) {
    if (!Array.isArray(texts) || texts.length === 0) return [];

    const protocol = slotConfig?.protocol || 'openai_embeddings';
    const baseUrl = trimSlash(slotConfig?.baseUrl || 'https://api.openai.com/v1');
    const model = String(slotConfig?.model || 'gemini-embedding-2').trim();
    const dimensions = Number(slotConfig?.dimensions) > 0 ? Number(slotConfig.dimensions) : undefined;

    if (protocol === 'openai_embeddings') {
        const url = baseUrl.endsWith('/embeddings') ? baseUrl : `${baseUrl}/embeddings`;
        const body = {
            model,
            input: texts,
            ...(dimensions ? { dimensions } : {}),
        };
        const data = await executeHttpJson({
            url,
            headers: buildAuthHeaders(slotConfig, 'bearer'),
            body,
            slotConfig,
            transport,
        });
        const list = Array.isArray(data?.data) ? data.data : [];
        const sorted = [...list].sort((a, b) => (a.index ?? 0) - (b.index ?? 0));
        return sorted.map(item => normalizeVector(item?.embedding || []));
    }

    if (protocol === 'google_embeddings') {
        const cleanModel = model.replace(/^models\//, '');
        const apiPrefix = /\/v1(?:beta1?)?$/i.test(baseUrl) ? baseUrl : `${baseUrl}/v1beta`;

        if (texts.length === 1) {
            const url = `${apiPrefix}/models/${encodeURIComponent(cleanModel)}:embedContent`;
            const body = {
                model: `models/${cleanModel}`,
                content: { parts: [{ text: texts[0] }] },
                taskType,
                ...(dimensions ? { outputDimensionality: dimensions } : {}),
            };
            const data = await executeHttpJson({
                url,
                headers: buildAuthHeaders(slotConfig, 'google'),
                body,
                slotConfig,
                transport,
            });
            return [normalizeVector(data?.embedding?.values || [])];
        }

        const url = `${apiPrefix}/models/${encodeURIComponent(cleanModel)}:batchEmbedContents`;
        const body = {
            requests: texts.map(t => ({
                model: `models/${cleanModel}`,
                content: { parts: [{ text: t }] },
                taskType,
                ...(dimensions ? { outputDimensionality: dimensions } : {}),
            })),
        };
        const data = await executeHttpJson({
            url,
            headers: buildAuthHeaders(slotConfig, 'google'),
            body,
            slotConfig,
            transport,
        });
        const embeddings = Array.isArray(data?.embeddings) ? data.embeddings : [];
        return embeddings.map(e => normalizeVector(e?.values || []));
    }

    throw new Error(`Unsupported Embedding protocol: ${protocol}`);
}

/** L2-normalize an embedding vector so cosine similarity becomes a fast dot product. */
export function normalizeVector(vec) {
    if (!Array.isArray(vec) || vec.length === 0) return [];
    let sumSq = 0;
    const out = new Array(vec.length);
    for (let i = 0; i < vec.length; i++) {
        const v = Number(vec[i]) || 0;
        out[i] = v;
        sumSq += v * v;
    }
    if (sumSq <= 1e-12) return out;
    const inv = 1 / Math.sqrt(sumSq);
    for (let i = 0; i < out.length; i++) out[i] *= inv;
    return out;
}

/** Cosine similarity between two vectors (works on both L2-normalized and raw vectors). */
export function cosineSimilarity(a, b) {
    if (!Array.isArray(a) || !Array.isArray(b) || a.length === 0 || a.length !== b.length) return 0;
    let dot = 0;
    let normA = 0;
    let normB = 0;
    for (let i = 0; i < a.length; i++) {
        dot += a[i] * b[i];
        normA += a[i] * a[i];
        normB += b[i] * b[i];
    }
    if (normA <= 1e-12 || normB <= 1e-12) return 0;
    return dot / (Math.sqrt(normA) * Math.sqrt(normB));
}

// ============================================================================
// 3. ARCHIVIST / SCRIBE LLM CLIENT
// ============================================================================

export async function generateArchivistText({ system = '', prompt, slotConfig, transport = {} }) {
    const protocol = slotConfig?.protocol || 'openai_chat';

    if (protocol === 'st_quiet' && typeof transport.stQuietGenerate === 'function') {
        return transport.stQuietGenerate({ system, prompt, slotConfig });
    }

    const baseUrl = trimSlash(slotConfig?.baseUrl || 'https://api.openai.com/v1');
    const model = String(slotConfig?.model || 'gemini-helium').trim();
    const maxTokens = Number(slotConfig?.maxTokens) || 4096;
    const temperature = slotConfig?.temperature !== undefined ? Number(slotConfig.temperature) : 0.2;

    if (protocol === 'openai_chat') {
        const url = baseUrl.endsWith('/chat/completions') ? baseUrl : `${baseUrl}/chat/completions`;
        const messages = [];
        if (system) messages.push({ role: 'system', content: system });
        messages.push({ role: 'user', content: prompt });

        const data = await executeHttpJson({
            url,
            headers: buildAuthHeaders(slotConfig, 'bearer'),
            body: {
                model,
                messages,
                max_tokens: maxTokens,
                temperature,
                stream: false,
            },
            slotConfig,
            transport,
            timeoutMs: 120000,
        });

        let content = data?.choices?.[0]?.message?.content ?? '';
        if (Array.isArray(content)) {
            content = content.map(part => part?.text ?? '').join('');
        }
        return String(content ?? '').trim();
    }

    if (protocol === 'google_generate') {
        const cleanModel = model.replace(/^models\//, '');
        const apiPrefix = /\/v1(?:beta1?)?$/i.test(baseUrl) ? baseUrl : `${baseUrl}/v1beta`;
        const url = `${apiPrefix}/models/${encodeURIComponent(cleanModel)}:generateContent`;
        const body = {
            ...(system ? { systemInstruction: { parts: [{ text: system }] } } : {}),
            contents: [{ role: 'user', parts: [{ text: prompt }] }],
            generationConfig: {
                temperature,
                maxOutputTokens: maxTokens,
            },
        };
        const data = await executeHttpJson({
            url,
            headers: buildAuthHeaders(slotConfig, 'google'),
            body,
            slotConfig,
            transport,
            timeoutMs: 120000,
        });
        const parts = data?.candidates?.[0]?.content?.parts || [];
        return parts
            .filter(p => !p?.thought && typeof p?.text === 'string')
            .map(p => p.text)
            .join('')
            .trim();
    }

    throw new Error(`Unsupported Archivist protocol: ${protocol}`);
}

/** Robustly extract a JSON object from LLM text (handles ```json fences and prose wrappers). */
export function extractJsonObject(text) {
    const raw = String(text ?? '').trim();
    if (!raw) return null;

    const fenced = /```(?:json)?\s*([\s\S]*?)```/i.exec(raw);
    const candidate = fenced ? fenced[1].trim() : raw;
    try {
        return JSON.parse(candidate);
    } catch {
        const start = candidate.indexOf('{');
        const end = candidate.lastIndexOf('}');
        if (start >= 0 && end > start) {
            try {
                return JSON.parse(candidate.slice(start, end + 1));
            } catch {
                return null;
            }
        }
        return null;
    }
}

/**
 * Fetch available model IDs for a given slot (`openai_*` -> `/models`, `google_*` -> `/v1beta/models`),
 * preferring the server plugin's `/models` endpoint (supports `secrets.json` & bypasses CORS) with
 * graceful direct-fetch fallback.
 */
export async function fetchAvailableModels({ slotConfig = {}, transport = {} } = {}) {
    const baseUrl = trimSlash(slotConfig?.baseUrl);
    if (!baseUrl) {
        throw new Error('Сначала укажите Base URL или выберите профиль подключения');
    }

    if (transport.useServerProxy && typeof transport.fetchModels === 'function') {
        const models = await transport.fetchModels({
            baseUrl,
            protocol: slotConfig?.protocol || '',
            apiKey: slotConfig?.apiKey || '',
            secretId: slotConfig?.secretId || '',
            secretKeyId: slotConfig?.secretKeyId || '',
        });
        if (Array.isArray(models)) return models;
    }

    const protocol = String(slotConfig?.protocol || '');
    const isGoogleNative = protocol.startsWith('google_')
        || (/generativelanguage\.googleapis\.com/i.test(baseUrl) && !/\/openai$/i.test(baseUrl));
    const headers = buildAuthHeaders(slotConfig, isGoogleNative ? 'google' : 'bearer');
    delete headers['Content-Type'];

    let url = `${baseUrl}/models`;
    if (isGoogleNative) {
        const prefix = /\/v1(?:beta|alpha)?$/i.test(baseUrl) ? baseUrl : `${baseUrl}/v1beta`;
        url = `${prefix}/models?pageSize=200`;
    }

    const payload = await executeHttpJson({
        url,
        method: 'GET',
        headers,
        slotConfig,
        transport,
        timeoutMs: 20000,
    });

    const rawList = Array.isArray(payload?.data)
        ? payload.data
        : (Array.isArray(payload?.models) ? payload.models : (Array.isArray(payload) ? payload : []));
    return [...new Set(
        rawList
            .map(item => {
                if (typeof item === 'string') return item.trim();
                const rawId = String(item?.id || item?.name || '').trim();
                return isGoogleNative ? rawId.replace(/^models\//i, '') : rawId;
            })
            .filter(Boolean),
    )].sort((a, b) => a.localeCompare(b));
}
