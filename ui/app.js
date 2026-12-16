const modal = document.getElementById('modal');
const modalTitle = document.getElementById('modal-title');
const modalBody = document.getElementById('modal-body');
const chatHistory = document.getElementById('chat-history');
const chatInput = document.getElementById('chat-input');
const sendButton = document.getElementById('send-btn');
const stopButton = document.getElementById('stop-btn');
const queueBar = document.getElementById('queue-bar');
const queueStatus = document.getElementById('queue-status');
const queueList = document.getElementById('queue-list');
const batchDialog = document.getElementById('batch-dialog');
const batchInput = document.getElementById('batch-input');
const batchCount = document.getElementById('batch-count');
const batchRunButton = document.getElementById('batch-run-btn');
const statusIndicator = document.getElementById('status-indicator');
const collectionLabel = document.getElementById('collection-label');
const treeFilter = document.getElementById('tree-filter');

let selectedInboxPaths = new Set();
let inboxTreeData = null;
let transcript = [];
let transcriptStartedAt = new Date().toISOString();

function downloadChat(includeDebug) {
    if (!transcript.length) {
        showModal('Download Chat', '<p>Send a message first. The initial welcome message is not a conversation.</p>');
        return;
    }
    const exportedAt = new Date().toISOString();
    const html = ChatExport.render({messages: transcript, sessionId: chatSessionId,
        startedAt: transcriptStartedAt, exportedAt,
        timezone: Intl.DateTimeFormat().resolvedOptions().timeZone,
        includeDebug, pending: pendingQuestions.length, running: Boolean(runningRequest)});
    const url = URL.createObjectURL(new Blob([html], {type: 'text/html;charset=utf-8'}));
    const link = document.createElement('a');
    link.href = url;
    link.download = `cobol-rag-chat-${exportedAt.replace(/[:.]/g, '-')}-${includeDebug ? 'debug' : 'clean'}.html`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
}
function newConversationId() {
    return window.crypto?.randomUUID?.()
        || `chat-${Date.now()}-${Math.random().toString(16).slice(2)}`;
}
// Each visible transcript owns its conversation. No localStorage or duplicated
// sessionStorage ID: new tabs and refreshed empty transcripts cannot inherit
// hidden context from another chat. Server memory remains opt-in.
let chatSessionId = newConversationId();
let serverConversationContext = null;

function observeConversationContext(context) {
    if (!context?.id) return;
    if (context.memory_enabled && serverConversationContext && serverConversationContext.id !== context.id) {
        appendMessage('assistant', 'The server conversation context was reset or expired. This question was processed without the previous chat context; restate the program and entity for follow-up questions.');
    }
    serverConversationContext = context;
}

function scrollChatToBottom() {
    chatHistory.scrollTo({
        top: chatHistory.scrollHeight,
        behavior: 'smooth',
    });
}

function toggleAccordion(element) {
    element.parentElement.classList.toggle('active');
}

function handleEnter(event) {
    if (event.key === 'Enter' && !event.shiftKey) {
        event.preventDefault();
        sendMessage();
    }
}

function showModal(title, contentHTML) {
    modalTitle.textContent = title;
    modalBody.innerHTML = contentHTML;
    modal.style.display = 'flex';
}

function closeModal() {
    modal.style.display = 'none';
}

window.addEventListener('click', event => {
    if (event.target === modal) {
        closeModal();
    }
});

function escapeHTML(value) {
    return String(value ?? '')
        .replaceAll('&', '&amp;')
        .replaceAll('<', '&lt;')
        .replaceAll('>', '&gt;')
        .replaceAll('"', '&quot;')
        .replaceAll("'", '&#039;');
}

function renderMarkdownLite(text) {
    const escaped = escapeHTML(text);
    const withCodeBlocks = escaped.replace(/```([\s\S]*?)```/g, (_match, code) => `<pre><code>${code.trim()}</code></pre>`);
    const paragraphs = withCodeBlocks
        .split(/\n{2,}/)
        .map(block => {
            if (block.startsWith('<pre>')) return block;
            const lines = block.split('\n');
            if (lines.every(line => line.trim().startsWith('- '))) {
                return `<ul>${lines.map(line => `<li>${line.trim().slice(2)}</li>`).join('')}</ul>`;
            }
            return `<p>${lines.join('<br>')}</p>`;
        });
    return paragraphs.join('');
}

function renderDebugDetails(debug, traceId = '') {
    return ChatExport.debugView(debug, traceId);
}

function setStatus(state, text) {
    statusIndicator.className = `status ${state}`;
    statusIndicator.textContent = text;
}

async function apiFetch(url, options) {
    const requestOptions = options || {};
    const headers = new Headers(requestOptions.headers || {});
    headers.set('X-Session-ID', chatSessionId);
    let response;
    try {
        response = await fetch(url, { ...requestOptions, headers });
    } catch (error) {
        if (error instanceof TypeError) {
            const connection = new Error('The browser could not reach the RAG API.', {cause: error});
            connection.name = 'RagConnectionError';
            throw connection;
        }
        throw error;
    }
    const contentType = response.headers.get('content-type') || '';
    const payload = contentType.includes('application/json') ? await response.json() : await response.text();
    if (!response.ok) {
        const detail = typeof payload === 'object' ? payload.detail || JSON.stringify(payload) : payload;
        throw new Error(detail || `Request failed with ${response.status}`);
    }
    return payload;
}

function renderTree(node) {
    const wrapper = document.createElement('div');
    wrapper.className = 'tree-node';
    wrapper.dataset.name = `${node.name} ${node.path}`.toLowerCase();

    const content = document.createElement('label');
    content.className = 'tree-node-content';
    content.title = node.path;

    const checkbox = document.createElement('input');
    checkbox.type = 'checkbox';
    checkbox.value = node.path;
    checkbox.checked = selectedInboxPaths.has(node.path);
    checkbox.addEventListener('change', event => {
        handleCheckboxChange(event.target.checked, node, wrapper);
    });

    const icon = document.createElement('span');
    icon.textContent = node.is_dir ? '▣' : '◻';

    const label = document.createElement('span');
    label.className = 'tree-label';
    label.textContent = node.name;

    content.append(checkbox, icon, label);
    wrapper.appendChild(content);

    if (node.is_dir && node.children?.length) {
        const children = document.createElement('div');
        children.className = 'tree-children';
        node.children.forEach(child => children.appendChild(renderTree(child)));
        wrapper.appendChild(children);
    }

    return wrapper;
}

function handleCheckboxChange(checked, node, element) {
    if (checked) {
        selectedInboxPaths.add(node.path);
    } else {
        selectedInboxPaths.delete(node.path);
    }

    if (!node.is_dir) return;
    element.querySelectorAll('.tree-children input[type="checkbox"]').forEach(checkbox => {
        checkbox.checked = checked;
        if (checked) {
            selectedInboxPaths.add(checkbox.value);
        } else {
            selectedInboxPaths.delete(checkbox.value);
        }
    });
}

function drawInboxTree() {
    const container = document.getElementById('inbox-tree');
    container.innerHTML = '';
    if (!inboxTreeData) {
        container.innerHTML = '<div class="empty-state">No inbox data loaded.</div>';
        return;
    }
    container.appendChild(renderTree(inboxTreeData));
    filterTree();
}

function filterTree() {
    const needle = treeFilter.value.trim().toLowerCase();
    document.querySelectorAll('.tree-node').forEach(node => {
        node.classList.toggle('hidden', Boolean(needle) && !node.dataset.name.includes(needle));
    });
}

async function loadHealth() {
    try {
        const data = await apiFetch('/api/health');
        setStatus('online', 'Online');
        const version = data.version || {};
        const code = version.running_commit ? ` · code ${version.running_commit}` : '';
        const thinking = data.settings ? (data.settings.live_thinking || data.settings.llm_thinking ? ' · thinking on' : ' · thinking off') : '';
        const stale = version.restart_needed ? ` · RESTART NEEDED (${version.commit_on_disk} on disk)` : '';
        collectionLabel.textContent = `${data.collection} · ${data.embedding}${code}${thinking}${stale}`;
        showThinkingSwitch(data.settings);
    } catch (error) {
        setStatus('offline', 'Offline');
        collectionLabel.textContent = 'API unavailable';
    }
}

let liveThinking = null;

function showThinkingSwitch(settings) {
    const button = document.getElementById('btn-thinking');
    if (!button || !settings || typeof settings.live_thinking !== 'boolean') return;
    liveThinking = settings.live_thinking;
    button.textContent = `Thinking: ${liveThinking ? 'on' : 'off'}`;
    button.setAttribute('aria-pressed', String(liveThinking));
    button.classList.toggle('active', liveThinking);
}

async function toggleThinking() {
    const button = document.getElementById('btn-thinking');
    if (liveThinking === null || !button) return;
    button.disabled = true;
    try {
        const data = await apiFetch('/api/settings/thinking', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({enabled: !liveThinking}),
        });
        showThinkingSwitch(data.settings);
        await loadHealth();
    } catch (error) {
        showModal('Thinking setting', `<p>${escapeHTML(error.message)}</p>`);
    } finally {
        button.disabled = false;
    }
}

async function loadInbox() {
    const container = document.getElementById('inbox-tree');
    container.innerHTML = '<div class="empty-state">Loading inbox...</div>';
    try {
        inboxTreeData = await apiFetch('/api/inbox');
        selectedInboxPaths.clear();
        drawInboxTree();
    } catch (error) {
        container.innerHTML = `<div class="empty-state">Could not load inbox: ${escapeHTML(error.message)}</div>`;
    }
}

async function syncSelected() {
    const button = document.getElementById('btn-sync');
    button.textContent = 'Syncing...';
    button.disabled = true;

    try {
        const payload = { paths: selectedInboxPaths.size ? Array.from(selectedInboxPaths) : null };
        const data = await apiFetch('/api/sync', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload),
        });
        showModal('Sync Complete', `
            <p><strong>Collection:</strong> ${escapeHTML(data.collection)}</p>
            <p><strong>Processed:</strong> ${escapeHTML(data.documents_processed)}</p>
            <p><strong>Added:</strong> ${escapeHTML(data.added)}</p>
            <p><strong>Updated:</strong> ${escapeHTML(data.updated)}</p>
            <p><strong>Skipped:</strong> ${escapeHTML(data.skipped)}</p>
        `);
        await loadHealth();
    } catch (error) {
        showModal('Sync Failed', `<p>${escapeHTML(error.message)}</p>`);
    } finally {
        button.textContent = 'Sync Selected';
        button.disabled = false;
    }
}

async function fetchConfig() {
    try {
        const data = await apiFetch('/api/config');
        showModal('Configuration', `<pre>${escapeHTML(JSON.stringify(data, null, 2))}</pre>`);
    } catch (error) {
        showModal('Config Error', `<p>${escapeHTML(error.message)}</p>`);
    }
}

async function fetchIndexInfo() {
    try {
        const data = await apiFetch('/api/index-info');
        showModal('Index Info', `<pre>${escapeHTML(JSON.stringify(data, null, 2))}</pre>`);
    } catch (error) {
        showModal('Index Error', `<p>${escapeHTML(error.message)}</p>`);
    }
}

async function resetCollection() {
    if (!confirm('Reset the configured Chroma collection?')) return;
    try {
        const data = await apiFetch('/api/reset', { method: 'POST' });
        showModal('Reset Collection', `<p>${escapeHTML(data.message)}</p>`);
        await loadHealth();
    } catch (error) {
        showModal('Reset Failed', `<p>${escapeHTML(error.message)}</p>`);
    }
}

function activityPhase(phase) {
    return ({resolution: 'Resolving the request and scope', decision: 'Selecting evidence tools or preparing the answer',
        review: 'Checking the answer against evidence', partial_synthesis: 'Preparing a supported partial answer',
        collection_scope_review: 'Checking that the collection matches the question',
        focused_partial_synthesis: 'Retrying with a shorter evidence packet',
        tool_repair: 'Correcting invalid tool arguments', answer_repair: 'Repairing an answer after validation',
        evidence_recovery: 'Retrieving missing evidence after validation', final_synthesis: 'Writing from existing evidence',
        input_translation: 'Translating the question', output_translation: 'Translating the answer',
        output_translation_repair: 'Repairing the answer translation'})[phase] || String(phase).replaceAll('_', ' ');
}

function activityValues(value) {
    return Array.isArray(value) ? value : typeof value === 'string' ? [value] : Array.isArray(value?.preview) ? value.preview : [];
}

function activityScope(scope = {}) {
    return [scope.program || activityValues(scope.programs).join(', '), scope.source_file,
        scope.paragraph ? 'paragraph ' + scope.paragraph : scope.identifier,
        scope.start != null ? 'lines ' + scope.start + '–' + (scope.end ?? scope.start) : '',
        scope.table ? 'table ' + scope.table : '',
        scope.terms ? 'terms ' + activityValues(scope.terms).join(', ') : '',
        scope.target ? 'target ' + activityValues(scope.target).join(', ') : ''].filter(Boolean).join(' · ');
}

function investigationFailureSummary(response) {
    const debug = response.debug;
    if (debug?.execution_strategy !== 'model_led_investigation' || debug.answer_status !== 'failed' ||
        debug.evidence_validation?.passed === true) return null;

    const steps = debug.investigation?.steps ?? debug.plan?.steps ?? [];
    const stopMessages = {
        stopped_no_progress: 'Repeated lookups stopped adding new evidence.',
        stopped_bounded_source_exploration: 'The bounded cross-program source search ended.',
        stopped_repeated_answer: 'The same draft failed validation twice.',
        stopped_repeated_protocol_error: 'The model repeated the same invalid response format after a retry.',
        stopped_repeated_request: 'The model kept requesting a lookup that added no evidence.',
        stopped_review_protocol_error: 'The reviewer did not return a usable validation response.',
        stopped_context_limit: 'The evidence and instructions exceeded the model request’s context limit.',
        stopped_deadline: 'The investigation reached its time limit.',
        stopped_tool_limit: 'The investigation reached its tool-call limit.',
        stopped_model_limit: 'The investigation reached its model-call or retry limit.',
    };
    const stop = steps.findLast(step => Object.hasOwn(stopMessages, step.status));
    const failedPartial = steps.findLast(step => step.status === 'partial_synthesis_rejected');
    const normalize = text => String(text).replace(/\s+/g, ' ').trim().slice(0, 340);
    const outcomes = steps.flatMap(step => {
        if (!step.tool || (step.status !== 'ok' && !(step.recovery === 'unresolved_program' && Number.isInteger(step.returned)))) return [];
        const scope = activityScope(step.args);
        const description = [step.tool.replaceAll('_', ' '), scope].filter(Boolean).join(' — ');
        const count = step.returned;
        const outcome = count === 0 && step.args?.limit === 0 ? 'count only'
            : count === 0 ? 'no rows returned' : Number.isInteger(count) ? count + ' rows returned' : 'completed';
        return [normalize(description + ' · ' + outcome)];
    });
    const latestChecks = [...new Set(outcomes.reverse())].slice(0, 3).reverse();
    const reason = failedPartial?.error || activityValues(debug.evidence_validation?.reasons ?? debug.validation?.reasons)
        .find(text => text && text !== 'budget_exhausted') ||
        (stop && (stop.error || activityValues(stop.issues)[0]));
    const sections = ['The investigation ended without a verified answer.'];
    if (latestChecks.length) {
        sections.push('Recent checks\n\n' + latestChecks.map(check => '- ' + check).join('\n'));
    }
    if (stop) sections.push('Why it stopped\n' + stopMessages[stop.status]);
    if (failedPartial) sections.push('The fallback did not produce a verified partial answer.');
    if (reason) sections.push('Last reported blocker\n' + normalize(reason));
    if (!stop && !reason) sections.push('The trace did not record an exact stop reason.');
    return sections.join('\n\n');
}

function activityMeaning(event) {
    const d = event.details || {};
    return d.purpose || ({
        model_end: 'The provider returned a response; its format and requested action are checked next.',
        model_decision: 'These are the next operations selected by the model, not a verified answer.',
        draft_ready: 'The draft still needs citation, coverage and factual checks before it is accepted.',
        source_selection: 'Inspecting indexed source-line evidence, not executing or reanalyzing the COBOL program.',
        file_read: 'The file read has completed; this is separate from model inference time.',
        file_cached: 'Previously loaded data is being reused; no new file was opened.',
        tool_cached: 'An earlier result is being reused; this adds no new evidence.',
        review_result: 'The independent reviewer has returned its verdict; failed findings may require another repair.',
    })[event.kind] || '';
}

function activityRow(event) {
    const row = document.createElement('li');
    row.className = 'activity-event activity-' + String(event.kind || 'action').replace(/[^a-z_]/g, '');
    const d = event.details || {};
    row.textContent = '[' + ((event.elapsed_ms || 0) / 1000).toFixed(1) + 's] ' + event.message
        + (d.phase ? ' · ' + activityPhase(d.phase) : '')
        + (d.tool ? ' · ' + d.tool : '')
        + (d.path ? '\n' + d.path : '')
        + (d.source_file ? '\n' + d.source_file + (d.first_line != null ? ':' + d.first_line + '–' + d.last_line : '') : '')
        + (d.paragraph ? ' · paragraph ' + d.paragraph : '')
        + (d.scope ? '\n' + activityScope(d.scope) : '')
        + (d.model ? '\nModel: ' + d.model + ' · call ' + d.call : '')
        + (d.programs?.length ? '\nPrograms in supplied scope: ' + activityValues(d.programs).join(', ') : '')
        + (activityMeaning(event) ? '\nWhy: ' + activityMeaning(event) : '')
        + (d.context_files?.length ? '\nSource context supplied: ' + d.context_files.join(', ') : '')
        + (d.context_chars != null ? '\nInput payload: ' + d.context_chars.toLocaleString('en-US') + ' characters (not a token estimate)' : '')
        + (d.context_rows != null ? ' · ' + d.context_rows + ' evidence rows in the supplied preview' : '')
        + (d.remaining_calls != null ? '\nRemaining model calls in this stage budget: ' + d.remaining_calls : '')
        + (d.outcome ? '\nResult: ' + d.outcome : '')
        + (d.next_hint ? '\nMeaning: ' + d.next_hint : '')
        + (d.tools?.length ? '\nNext tools: ' + d.tools.join(', ') : '')
        + (d.matches?.length ? '\nLocations: ' + d.matches.map(m => m.paragraph + ' (' + m.start + '–' + m.end + ')').join(', ') : '')
        + (d.returned != null ? ' · ' + d.returned + ' rows' : '')
        + (d.checks?.length ? '\nValidation findings: ' + JSON.stringify(d.checks) : '')
        + (d.duration_ms != null ? ' · ' + (d.duration_ms / 1000).toFixed(2) + 's' : '')
        + (d.token_usage ? ' · in ' + d.token_usage.input_tokens + ' / out ' + d.token_usage.output_tokens + ' tokens' : '');
    if (Object.keys(d).length) {
        const details = document.createElement('details');
        const summary = document.createElement('summary');
        summary.textContent = 'Technical details';
        const raw = document.createElement('pre');
        raw.textContent = JSON.stringify(d, null, 2);
        details.append(summary, raw);
        row.appendChild(details);
    }
    if (Array.isArray(d.source_preview) && d.source_preview.length) {
        const source = document.createElement('pre');
        source.className = 'activity-source-preview';
        source.textContent = 'Recorded source excerpt (not a verified answer):\n' + d.source_preview.map(r =>
            (r.source_file || '') + ':' + (r.line ?? r.line_start ?? '?') + '  ' + (r.text || '')).join('\n');
        row.appendChild(source);
    }
    return row;
}

function appendMessage(role, content, sources = [], metadata = null) {
    transcript.push({role, content, sources, metadata, timestamp: new Date().toISOString()});
    const msgDiv = document.createElement('div');
    msgDiv.className = `message ${role}`;

    const avatar = document.createElement('div');
    avatar.className = 'avatar';
    avatar.textContent = role === 'user' ? 'U' : 'AI';

    const contentDiv = document.createElement('div');
    contentDiv.className = 'content';
    contentDiv.innerHTML = renderMarkdownLite(content);

    const understood = role === 'assistant'
        ? ChatExport.understoodText(metadata?.understood ?? metadata?.debug?.understood) : '';
    if (understood) {
        const note = document.createElement('div');
        note.className = 'answer-understood';
        note.textContent = understood;
        note.title = 'How the system read this follow-up. If this is wrong, the answer is about something else: rephrase the question with the names in it.';
        contentDiv.prepend(note);
    }

    if (role === 'assistant' && metadata?.runtime) {
        const metrics = document.createElement('div');
        metrics.className = 'answer-runtime';
        metrics.textContent = ChatExport.runtimeSummary(metadata.runtime)
            + (typeof metadata.runtime.label === 'string' ? ' · ' + metadata.runtime.label : '');
        metrics.title = 'Server processing time (not queue wait). Provider-reported input/output tokens across planning, answers, review and retries; excludes embeddings. Missing counts are not estimated.';
        contentDiv.appendChild(metrics);
    }

    if (role === 'assistant' && metadata?.execution_mode) {
        const metaDiv = document.createElement('div');
        metaDiv.className = 'answer-meta';
        const category = metadata.plan?.category || metadata.route || '';
        const planner = metadata.plan?.planner_source || '';
        const strategy = metadata.debug?.execution_strategy || '';
        const evidenceState = metadata.debug?.evidence_disposition?.state || '';
        metaDiv.innerHTML = [
            `<span>${escapeHTML(metadata.execution_mode.replaceAll('_', ' '))}</span>`,
            strategy ? `<span>${escapeHTML(strategy.replaceAll('_', ' '))}</span>` : '',
            evidenceState ? `<span>${escapeHTML(evidenceState.replaceAll('_', ' '))}</span>` : '',
            category ? `<span>${escapeHTML(category.replaceAll('_', ' '))}</span>` : '',
            planner ? `<span>${escapeHTML(planner.replaceAll('_', ' '))}</span>` : '',
        ].filter(Boolean).join('');
        contentDiv.prepend(metaDiv);
    }

    if (role === 'assistant' && metadata?.live_progress?.length) {
        const activity = document.createElement('details');
        activity.className = 'answer-activity';
        const summary = document.createElement('summary');
        summary.textContent = 'Recorded activity · ' + metadata.live_progress.length + (metadata.live_progress_truncated ? ' recent events (earlier events omitted)' : ' events');
        const log = document.createElement('ol');
        for (const event of metadata.live_progress) {
            log.appendChild(activityRow(event));
        }
        activity.append(summary, log);
        contentDiv.appendChild(activity);
    }

    if (sources?.length) {
        const sourcesDiv = document.createElement('div');
        sourcesDiv.className = 'sources-box';
        sourcesDiv.innerHTML = `<h4>Sources</h4><ul>${sources.map(source => {
            const label = source.source_file || source.evidence_path || source.source_path || source.source_id || 'source';
            const details = [source.chunk_type, source.paragraph, source.variable].filter(Boolean).join(' · ');
            return `<li>${escapeHTML(label)}${details ? `<br><small>${escapeHTML(details)}</small>` : ''}</li>`;
        }).join('')}</ul>`;
        contentDiv.appendChild(sourcesDiv);
    }

    if (role === 'assistant' && metadata?.debug) {
        const debugDiv = document.createElement('div');
        debugDiv.innerHTML = renderDebugDetails(metadata.debug, metadata.trace_id || '');
        if (debugDiv.firstElementChild) contentDiv.appendChild(debugDiv.firstElementChild);
    }

    msgDiv.append(avatar, contentDiv);
    chatHistory.appendChild(msgDiv);
    scrollChatToBottom();
}

function shuffleItems(items) {
    const shuffled = [...items];
    for (let index = shuffled.length - 1; index > 0; index -= 1) {
        const randomIndex = Math.floor(Math.random() * (index + 1));
        [shuffled[index], shuffled[randomIndex]] = [shuffled[randomIndex], shuffled[index]];
    }
    return shuffled;
}

function createWaitingExperience(requestId) {
    const element = document.createElement('div');
    element.className = 'message assistant loading waiting-experience';
    const avatar = document.createElement('div');
    avatar.className = 'avatar';
    avatar.textContent = 'AI';
    const content = document.createElement('div');
    content.className = 'content waiting-content';
    const header = document.createElement('div');
    header.className = 'waiting-header';
    const title = document.createElement('strong');
    title.textContent = 'Live RAG activity · detailed execution log';
    const elapsed = document.createElement('span');
    elapsed.className = 'waiting-elapsed';
    header.append(title, elapsed);
    const note = document.createElement('p');
    note.className = 'activity-note';
    note.textContent = 'Recorded actions, source lookups and validation—not private model reasoning. A running model call may have no new events.';
    const state = document.createElement('div');
    state.className = 'activity-state';
    state.setAttribute('role', 'status');
    state.textContent = 'Waiting for the server to receive this question…';
    const purpose = document.createElement('p');
    purpose.className = 'activity-purpose';
    const target = document.createElement('p');
    target.className = 'activity-target';
    const modelWait = document.createElement('p');
    modelWait.className = 'activity-model-wait';
    const list = document.createElement('ol');
    list.className = 'activity-list';
    const stats = document.createElement('div');
    stats.className = 'activity-stats';
    stats.textContent = 'Observed: 0 files read · 0 tool calls · 0 model calls';
    // Opt-in (COBOL_RAG_STREAM_THINKING): the model's own thinking, streamed live. Plain text only.
    const thinking = document.createElement('div');
    thinking.className = 'activity-thinking';
    thinking.hidden = true;
    const thinkingTitle = document.createElement('p');
    thinkingTitle.className = 'activity-thinking-title';
    thinkingTitle.textContent = 'Model thinking · live, unverified (the answer is checked separately)';
    const thinkingBody = document.createElement('pre');
    thinkingBody.className = 'activity-thinking-body';
    thinking.append(thinkingTitle, thinkingBody);
    content.append(header, note, state, purpose, target, modelWait, thinking, stats, list);
    element.append(avatar, content);
    let destroyed = false, cursor = 0, thoughtCursor = 0, timer = null, controller = null, inFlight = null;
    const MAX_THINKING_CHARS = 20000;
    let failures = 0;
    const events = [];
    const files = new Set();
    let toolCalls = 0, modelCalls = 0, truncated = false;
    let activeModel = null;
    const started = Date.now();
    function show(event) {
        events.push(event);
        if (events.length > 200) { events.shift(); truncated = true; }
        const details = event.details || {};
        if (event.kind === 'file_read' && details.path) files.add(details.path);
        if (event.kind === 'tool_start') toolCalls++;
        if (event.kind === 'model_start') {
            modelCalls++;
            activeModel = {started: Date.now(), phase: details.phase, call: details.call};
        }
        if (event.kind === 'model_end' || event.kind === 'model_error' || event.kind === 'finished' || event.kind === 'error') {
            activeModel = null;
            modelWait.textContent = '';
        }
        stats.textContent = 'Observed: ' + files.size + ' files read · ' + toolCalls + ' tool calls · ' + modelCalls + ' model calls';
        const follow = !Number.isFinite(list.clientHeight) || list.scrollHeight - list.scrollTop - list.clientHeight < 60;
        list.appendChild(activityRow(event));
        while (list.childElementCount > 200) list.firstElementChild.remove();
        state.textContent = details.phase ? activityPhase(details.phase) + ' · ' + event.message
            : event.message + (details.path ? ' ' + details.path : '')
                + (details.source_file ? ' ' + details.source_file : '');
        purpose.textContent = activityMeaning(event);
        target.textContent = details.path ? 'File: ' + details.path
            : details.context_files?.length ? 'Source context supplied: ' + details.context_files.join(', ')
            : details.scope ? activityScope(details.scope)
            : details.source_file ? details.source_file + (details.first_line != null ? ':' + details.first_line + '–' + details.last_line : '')
            : details.outcome || (details.tools?.length ? 'Next tools: ' + details.tools.join(', ') : '');
        if (follow) list.scrollTop = list.scrollHeight;
    }
    function refresh() {
        if (destroyed || inFlight) return inFlight;
        controller = new AbortController();
        const timeout = setTimeout(() => controller?.abort(), 5000);
        inFlight = (async () => {
            try {
                const data = await apiFetch('/api/chat/progress/' + encodeURIComponent(requestId) + '?after=' + cursor
                    + '&thought_after=' + thoughtCursor, {signal: controller.signal});
                if (destroyed) return;
                failures = 0;
                if (data.truncated) {
                    truncated = true;
                    note.textContent = 'Earlier events were omitted; showing recent recorded activity'
                        + (thinking.hidden ? ', not private model reasoning' : ' and the model\'s live thinking')
                        + '. Indexed source views are distinguished from original-file reads.';
                }
                for (const event of data.events || []) {
                    if (event.sequence > cursor) { show(event); cursor = event.sequence; }
                }
                const thought = data.thought;
                if (thought && Number.isInteger(thought.total) && thought.total > thoughtCursor) {
                    const follow = !Number.isFinite(thinkingBody.clientHeight)
                        || thinkingBody.scrollHeight - thinkingBody.scrollTop - thinkingBody.clientHeight < 60;
                    const text = (thought.truncated ? '…' : '') + String(thought.text || '');
                    thinkingBody.textContent = (thinkingBody.textContent + text).slice(-MAX_THINKING_CHARS);
                    thoughtCursor = thought.total;
                    if (thinking.hidden) note.textContent = 'Recorded actions, source lookups and validation, plus the model\'s live '
                        + 'thinking below (unverified; the answer is checked separately).';
                    thinking.hidden = false;
                    if (follow) thinkingBody.scrollTop = thinkingBody.scrollHeight;
                }
            } catch (error) {
                if (!destroyed && ++failures >= 3) state.textContent = 'Activity feed temporarily unavailable. The answer request is still running.';
            } finally {
                clearTimeout(timeout);
                inFlight = null;
                if (!destroyed) timer = setTimeout(refresh, 1500);
            }
        })();
        return inFlight;
    }
    const clock = setInterval(() => {
        elapsed.textContent = Math.floor((Date.now() - started) / 1000) + 's';
        if (activeModel) {
            const seconds = Math.floor((Date.now() - activeModel.started) / 1000);
            modelWait.textContent = 'Last reported: model call ' + (activeModel.call ?? '') + ' · waiting for a complete provider response (' + seconds
                + 's observed). No new file-read event is reported while the model is generating. Token counts arrive after the response; no ETA is available.';
        }
    }, 1000);
    refresh();
    return {
        element,
        snapshot() { return events.slice(); },
        truncated() { return truncated; },
        finish() { show({kind: 'client_result', message: 'Answer received.', elapsed_ms: Date.now() - started, details: {}}); },
        destroy() { destroyed = true; clearInterval(clock); clearTimeout(timer); controller?.abort(); }
    };
}

// Questions waiting to be asked, and the controller for the one in flight.
// Queued questions run strictly one at a time: each answer becomes context for
// the next, so overlapping them would resolve follow-ups against the wrong turn.
let pendingQuestions = [];
let runningRequest = null;

function splitQuestions(text) {
    return text
        .split(/\r\n|\n|\r/)
        .map(line => line.trim())
        .filter(Boolean);
}

function renderQueue() {
    queueList.innerHTML = '';
    if (!pendingQuestions.length) {
        queueBar.hidden = true;
        return;
    }
    queueBar.hidden = false;
    queueStatus.textContent = `${pendingQuestions.length} question${pendingQuestions.length === 1 ? '' : 's'} queued`;
    pendingQuestions.forEach(question => {
        const item = document.createElement('li');
        item.textContent = question;
        queueList.appendChild(item);
    });
}

function setRunning(isRunning) {
    sendButton.hidden = isRunning;
    stopButton.hidden = !isRunning;
    sendButton.disabled = isRunning;
}

// A long answer can finish after the browser has stopped waiting for its HTTP response while
// the server keeps working. Ask the server for the finished answer by its request id.
const RECOVERY_POLL_MS = 3000;
const RECOVERY_MAX_WAIT_MS = 20 * 60 * 1000;

async function recoverAnswer(requestId, signal) {
    const deadline = Date.now() + RECOVERY_MAX_WAIT_MS;
    let finishedPolls = 0;
    while (!signal.aborted && Date.now() < deadline) {
        try {
            const result = await apiFetch(`/api/chat/result/${encodeURIComponent(requestId)}`, { signal });
            if (result && typeof result.answer === 'string') return result;
            // 202: still running, or finished a moment ago. Give a finished request a few polls to appear.
            finishedPolls = result?.status === 'finished' ? finishedPolls + 1 : 0;
            if (finishedPolls > 3) return null;
        } catch (error) {
            if (error.name === 'AbortError') throw error;
            if (error.name !== 'RagConnectionError') return null;  // 404: nothing is recoverable
            // The server is still unreachable: keep trying until the deadline.
        }
        await new Promise(resolve => {
            const timer = setTimeout(resolve, RECOVERY_POLL_MS);
            signal.addEventListener('abort', () => { clearTimeout(timer); resolve(); }, { once: true });
        });
    }
    if (signal.aborted) throw Object.assign(new Error('aborted'), { name: 'AbortError' });
    return null;
}

async function askOne(text) {
    appendMessage('user', text);
    const requestId = newConversationId();
    const waiting = createWaitingExperience(requestId);
    chatHistory.appendChild(waiting.element);
    scrollChatToBottom();

    runningRequest = new AbortController();
    try {
        let data;
        try {
            data = await apiFetch('/api/chat', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ message: text, request_id: requestId }),
                signal: runningRequest.signal,
            });
        } catch (error) {
            if (error.name !== 'RagConnectionError') throw error;
            // The browser lost the response, not necessarily the answer.
            data = await recoverAnswer(requestId, runningRequest.signal);
            if (!data) throw error;
        }
        observeConversationContext(data.session_context);
        if (data.execution_mode === 'cancelled') {
            appendMessage('assistant', 'Stopped. This answer was discarded and is not part of the chat memory.');
            return false;
        }
        waiting.finish?.();
        data.live_progress = waiting.snapshot?.() || [];
        data.live_progress_truncated = waiting.truncated?.() || false;
        appendMessage('assistant', investigationFailureSummary(data) ?? data.answer, data.sources, data);
        return true;
    } catch (error) {
        if (error.name === 'AbortError') {
            appendMessage('assistant', 'Stopped. This answer was discarded and is not part of the chat memory.');
            return false;
        }
        const transportFailure = error.name === 'RagConnectionError';
        appendMessage('assistant', transportFailure
            ? '**Connection error:** The browser did not receive a response from the RAG API. The server may still be processing this question; check API health before retrying.'
            : `**Error:** ${error.message}`, [], {live_progress: waiting.snapshot?.() || []});
        return true;
    } finally {
        runningRequest = null;
        waiting.destroy();
        waiting.element.remove();
    }
}

async function drainQueue() {
    setRunning(true);
    try {
        while (pendingQuestions.length) {
            const next = pendingQuestions.shift();
            renderQueue();
            const keepGoing = await askOne(next);
            if (!keepGoing) {
                // A stop applies to the whole batch: the questions behind it were
                // queued expecting the earlier answers to be in context.
                const skipped = pendingQuestions.length;
                pendingQuestions = [];
                renderQueue();
                if (skipped) {
                    appendMessage('assistant', `${skipped} queued question${skipped === 1 ? '' : 's'} cancelled.`);
                }
                break;
            }
        }
    } finally {
        setRunning(false);
        renderQueue();
        chatInput.focus();
    }
}

async function enqueueQuestions(questions) {
    if (!questions.length) return;
    pendingQuestions = pendingQuestions.concat(questions);
    renderQueue();

    // Already draining means this batch was appended to the running queue and
    // will be picked up in turn, so a second loop must not start.
    if (runningRequest || sendButton.hidden) return;
    await drainQueue();
}

async function sendMessage() {
    const questions = splitQuestions(chatInput.value);
    if (!questions.length) return;
    chatInput.value = '';
    chatInput.style.height = 'auto';
    await enqueueQuestions(questions);
}

function updateBatchCount() {
    const count = splitQuestions(batchInput.value).length;
    batchCount.textContent = `${count} question${count === 1 ? '' : 's'}`;
    batchRunButton.disabled = count === 0;
}

document.getElementById('open-batch-btn').addEventListener('click', () => {
    updateBatchCount();
    batchDialog.showModal();
});
batchInput.addEventListener('input', updateBatchCount);
document.getElementById('batch-cancel-btn').addEventListener('click', () => batchDialog.close());
document.getElementById('batch-form').addEventListener('submit', event => {
    event.preventDefault();
    if (!batchDialog.open) return;
    const questions = splitQuestions(batchInput.value);
    if (!questions.length) return;
    batchInput.value = '';
    updateBatchCount();
    batchDialog.close();
    void enqueueQuestions(questions);
});

async function stopChat() {
    if (runningRequest) {
        runningRequest.abort();
    }
    try {
        await apiFetch('/api/chat/cancel', { method: 'POST' });
    } catch (error) {
        // The abort above already stopped the wait; a failed cancel only means
        // the discarded answer may still land in memory, which reset clears.
        console.warn('cancel request failed', error);
    }
}

async function resetChat() {
    pendingQuestions = [];
    renderQueue();
    if (runningRequest) {
        runningRequest.abort();
    }
    try {
        await apiFetch('/api/chat/reset', { method: 'POST' });
        chatSessionId = newConversationId();
        serverConversationContext = null;
        chatHistory.innerHTML = '';
        transcript = [];
        transcriptStartedAt = new Date().toISOString();
        appendMessage('assistant', 'Chat memory cleared. What should we inspect next?');
    } catch (error) {
        showModal('Chat Reset Failed', `<p>${escapeHTML(error.message)}</p>`);
    } finally {
        setRunning(false);
    }
}

chatInput.addEventListener('input', function() {
    this.style.height = 'auto';
    this.style.height = `${this.scrollHeight}px`;
});

function initSidebar() {
    const layout = document.getElementById('app-layout');
    const sidebar = document.getElementById('workspace-sidebar');
    const toggle = document.getElementById('toggle-sidebar');
    const close = document.getElementById('close-sidebar');
    const preferenceKey = 'cobol-rag.sidebar';
    const narrowLayout = window.matchMedia('(max-width: 760px)');
    let preference;
    try {
        preference = window.localStorage.getItem(preferenceKey);
    } catch {
        // The controls still work when browser storage is unavailable.
    }

    function setOpen(open) {
        if (!open && sidebar.contains(document.activeElement)) toggle.focus();
        sidebar.hidden = !open;
        layout.dataset.sidebar = open ? 'open' : 'closed';
        toggle.setAttribute('aria-expanded', String(open));
        toggle.title = open ? 'Hide sidebar' : 'Show sidebar';
    }

    function choose(open) {
        preference = open ? 'open' : 'closed';
        setOpen(open);
        try {
            window.localStorage.setItem(preferenceKey, preference);
        } catch {
            // The preference still applies for the current page.
        }
    }

    function applyDefault() {
        setOpen(preference === 'open' || (preference !== 'closed' && !narrowLayout.matches));
    }

    applyDefault();
    narrowLayout.addEventListener('change', applyDefault);
    toggle.addEventListener('click', () => choose(sidebar.hidden));
    close.addEventListener('click', () => {
        choose(false);
        toggle.focus();
    });
}

document.addEventListener('DOMContentLoaded', () => {
    initSidebar();
    loadHealth();
    loadInbox();
});
