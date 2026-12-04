const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');

const ui = path.join(__dirname, '../ui');
const script = fs.readFileSync(path.join(ui, 'app.js'), 'utf8');
const html = fs.readFileSync(path.join(ui, 'index.html'), 'utf8');
const tick = () => new Promise(resolve => setImmediate(resolve));

function page() {
    const timers = new Map();
    let nextTimer = 0;
    function element() {
        const listeners = new Map();
        return {
            children: [],
            get childElementCount() { return this.children.length; },
            get firstElementChild() { return this.children[0]; },
            value: '', textContent: '', hidden: false, open: false, style: {},
            addEventListener(type, handler) { listeners.set(type, handler); },
            emit(type) { listeners.get(type)({preventDefault() {}}); },
            showModal() { this.open = true; },
            close() { this.open = false; },
            appendChild(child) { child.parent = this; this.children.push(child); },
            append(...children) { this.children.push(...children); },
            prepend(child) { this.children.unshift(child); },
            setAttribute() {},
            remove() { if (this.parent) this.parent.children = this.parent.children.filter(child => child !== this); },
            scrollTo() {}, focus() {},
        };
    }
    const elements = new Map(Array.from(html.matchAll(/\bid="([^"]+)"/g),
        match => [match[1], element()]));
    const requests = [];
    const messages = [];
    const progressRequests = [];
    const resultRequests = [];
    const context = vm.createContext({
        AbortController, console, ChatExport: require('../ui/chat-export.js'),
        resultHandler: () => Promise.reject(new Error('No answer is available for this request.')),
        document: {getElementById: id => elements.get(id), addEventListener() {}, createElement: element},
        window: {localStorage: {getItem: () => 'test-session'}, addEventListener() {}},
        messages,
        progressResponse: {},
        setInterval(callback) { const id = ++nextTimer; timers.set(id, callback); return id; },
        clearInterval(id) { timers.delete(id); },
        setTimeout(callback) { const id = ++nextTimer; timers.set(id, () => { timers.delete(id); callback(); }); return id; },
        clearTimeout(id) { timers.delete(id); },
        request(url, options) {
            if (url.startsWith('/api/chat/progress/')) {
                progressRequests.push(url);
                return Promise.resolve(context.progressResponse);
            }
            if (url.startsWith('/api/chat/result/')) {
                resultRequests.push(url);
                return context.resultHandler(url, options);
            }
            if (url !== '/api/chat') return Promise.resolve({});
            return new Promise((resolve, reject) => {
                requests.push({message: JSON.parse(options.body).message, resolve, reject});
                options.signal.addEventListener('abort', () => {
                    reject(Object.assign(new Error('aborted'), {name: 'AbortError'}));
                }, {once: true});
            });
        },
    });
    vm.runInContext(script + `
        apiFetch = request;
        const originalAppendMessage = appendMessage;
        const originalWaitingExperience = createWaitingExperience;
        createWaitingExperience = () => ({element: {remove() {}}, destroy() {}});
        appendMessage = (role, text) => messages.push([role, text]);
    `, context);
    return {get: id => elements.get(id), requests, messages, timers, progressRequests, resultRequests,
            setProgress: value => { context.progressResponse = value; },
            setResults: handler => { context.resultHandler = handler; },
            fireTimers: () => [...timers.values()].forEach(fire => fire()),
            activity: () => vm.runInContext("originalWaitingExperience('test-request')", context),
            stop: () => vm.runInContext('stopChat()', context),
            send: () => vm.runInContext('sendMessage()', context),
            reset: () => vm.runInContext('resetChat()', context),
            session: () => vm.runInContext('chatSessionId', context),
            observe: value => { context.incoming = value; vm.runInContext('observeConversationContext(incoming)', context); },
            showAnswer: metadata => { context.metadata = metadata; vm.runInContext("originalAppendMessage('assistant', 'Supported answer', [], metadata)", context); }};
}

test('live activity renders real events safely and stops every timer on cleanup', async () => {
    const chat = page();
    chat.setProgress({events: [{sequence: 1, kind: 'tool_start', message: 'Reading evidence.', elapsed_ms: 1200,
        details: {tool: 'source', scope: {program: 'DEMO', paragraph: '<script>not html</script>'}}}]});
    const activity = chat.activity();
    await tick();
    assert.match(chat.progressRequests[0], /test-request\?after=0/);
    const content = activity.element.children[1];
    const list = content.children.find(child => child.className === 'activity-list');
    assert.match(list.children[0].textContent, /source[\s\S]*DEMO.*<script>/);
    assert.equal(list.children[0].innerHTML, undefined);
    assert.equal(activity.snapshot().length, 1);
    assert.ok(chat.timers.size > 0);
    activity.destroy();
    assert.equal(chat.timers.size, 0);
});

test('detailed activity shows exact paths, expandable metadata and safe source previews', async () => {
    const chat = page();
    chat.setProgress({events: [
        {sequence: 1, kind: 'file_open', message: 'Opening file.', elapsed_ms: 10,
            details: {path: '/workspace/.runs/DEMO/program.source_lines.jsonl', bytes: 1000}},
        {sequence: 2, kind: 'tool_end', message: 'Evidence lookup completed.', elapsed_ms: 20,
            details: {tool: 'source', source_preview: [{source_file: 'DEMO.CBL', line: 7, text: "DISPLAY '<script>not html</script>'."}]}}
    ]});
    const activity = chat.activity();
    await tick();
    const list = activity.element.children[1].children.find(child => child.className === 'activity-list');
    assert.match(list.children[0].textContent, /\/workspace\/\.runs\/DEMO\/program.source_lines.jsonl/);
    assert.ok(list.children[0].children.some(child => child.children[0].textContent.includes('Technical details')));
    const preview = list.children[1].children.find(child => child.className === 'activity-source-preview');
    assert.match(preview.textContent, /DEMO.CBL:7.*<script>/);
    assert.equal(preview.innerHTML, undefined);
    activity.destroy();
});

test('live model stage explains purpose, supplied files and waiting instead of inventing thoughts', async () => {
    const chat = page();
    chat.setProgress({events: [{sequence: 1, kind: 'model_start', message: 'Model request started.', elapsed_ms: 100,
        details: {phase: 'tool_repair', model: 'Qwen', call: 4,
            purpose: 'Correct a failed tool request against its argument schema.',
            context_files: ['DEMO: DEMO.CBL'], context_chars: 12000, context_rows: 32, remaining_calls: 8}}]});
    const activity = chat.activity();
    await tick();
    const content = activity.element.children[1];
    assert.match(content.children.find(child => child.className === 'activity-purpose').textContent, /Correct a failed tool/);
    assert.match(content.children.find(child => child.className === 'activity-target').textContent, /Source context supplied: DEMO: DEMO.CBL/);
    const log = content.children.find(child => child.className === 'activity-list');
    assert.match(log.children[0].textContent, /Correcting invalid tool arguments/);
    assert.match(log.children[0].textContent, /12,000 characters \(not a token estimate\)/);
    for (const callback of [...chat.timers.values()]) callback();
    assert.match(content.children.find(child => child.className === 'activity-model-wait').textContent, /waiting for a complete provider response/);
    await tick();
    chat.setProgress({events: [{sequence: 2, kind: 'model_end', message: 'Model response received.', details: {phase: 'tool_repair'}}]});
    for (const callback of [...chat.timers.values()]) callback();
    await tick();
    assert.equal(content.children.find(child => child.className === 'activity-model-wait').textContent, '');
    activity.destroy();
    assert.equal(chat.timers.size, 0);
});

test('zero matches and no-progress findings are visible without expanding raw details', async () => {
    const chat = page();
    chat.setProgress({events: [{sequence: 1, kind: 'tool_end', message: 'Evidence lookup completed.',
        details: {tool: 'source_outline', returned: 0, outcome: 'No matching recorded procedure paragraphs. This does not prove behavior is absent.',
            purpose: 'Locate matching paragraphs.', next_hint: 'Try literal source or a different member.'}},
        {sequence: 2, kind: 'no_progress', message: 'This round added no new evidence facts.',
            details: {purpose: 'Repeated or cached lookups are not new source evidence.'}}]});
    const activity = chat.activity();
    await tick();
    const content = activity.element.children[1];
    const list = content.children.find(child => child.className === 'activity-list');
    assert.match(list.children[0].textContent, /does not prove behavior is absent/);
    assert.match(list.children[0].textContent, /Try literal source/);
    assert.match(list.children[1].textContent, /Repeated or cached lookups/);
    activity.destroy();
});

test('bounded truncated scope lists render safely without HTML or join errors', async () => {
    const chat = page();
    chat.setProgress({events: [{sequence: 1, kind: 'tool_start', message: 'Reading evidence.',
        details: {tool: 'query', scope: {programs: {preview: ['A', '<script>'], total: 30, truncated: true}, table: 'calls'}}}]});
    const activity = chat.activity();
    await tick();
    const list = activity.element.children[1].children.find(child => child.className === 'activity-list');
    assert.match(list.children[0].textContent, /A, <script>.*table calls/);
    assert.equal(list.children[0].innerHTML, undefined);
    activity.destroy();
});

test('answer bubble displays metrics outside collapsed debug details', () => {
    const chat = page();
    chat.showAnswer({runtime: {duration_ms: 2500, token_usage: {input_tokens: 1000,
        output_tokens: 200, total_tokens: 1200, complete: true, reported_calls: 2, model_calls: 2}}});
    const message = chat.get('chat-history').children.at(-1);
    const content = message.children.find(child => child.className === 'content');
    const metrics = content.children.find(child => child.className === 'answer-runtime');
    assert.equal(metrics.textContent, 'Time: 2.5s · Tokens: 1,200 (in 1,000 / out 200)');
    assert.match(metrics.title, /planning.*review.*retries/);
});

test('new tabs and empty refreshed transcripts get different conversation IDs', () => {
    const first = page(), second = page();
    assert.notEqual(first.session(), second.session());
    assert.notEqual(first.session(), 'test-session');
});

test('reset rotates chat identity as well as clearing the visible transcript', async () => {
    const chat = page(), oldId = chat.session();
    await chat.reset();
    assert.notEqual(chat.session(), oldId);
    assert.match(chat.messages.at(-1)[1], /memory cleared/);
});

test('server restart is disclosed only for a memory-enabled conversation', () => {
    const chat = page();
    chat.observe({id: 'old-server', memory_enabled: true});
    chat.observe({id: 'new-server', memory_enabled: true});
    assert.equal(chat.messages.length, 1);
    assert.match(chat.messages[0][1], /processed without the previous chat context/);
    chat.observe({id: 'another-server', memory_enabled: false});
    assert.equal(chat.messages.length, 1);
});

test('a cancelled server response is discarded rather than shown as an answer', async () => {
    const chat = page();
    chat.get('chat-input').value = 'A question';
    const sending = chat.send();
    chat.requests[0].resolve({answer: 'Obsolete answer', execution_mode: 'cancelled'});
    await sending;
    assert.ok(chat.messages.some(message => /discarded/.test(message[1])));
    assert.ok(!chat.messages.some(message => message[1] === 'Obsolete answer'));
});

test('failed investigations surface recorded checks and the stop reason in the chat', async () => {
    const chat = page();
    chat.get('chat-input').value = 'How is AMOUNT assigned in DEMO?';
    const sending = chat.send();
    chat.requests[0].resolve({
        answer: 'Generic failure',
        debug: {
            execution_strategy: 'model_led_investigation',
            answer_status: 'failed',
            evidence_validation: {passed: false, reasons: ['The draft did not cite the enclosing condition.']},
            investigation: {steps: [
                {tool: 'source_range', args: {program: 'DEMO', start: 8, end: 11}, status: 'ok', returned: 4},
                {tool: 'search', args: {programs: ['DEMO']}, recovery: 'unresolved_program', returned: 0},
                {status: 'stopped_no_progress'},
                {status: 'partial_synthesis_rejected', error: 'The reviewer could not verify the enclosing condition.'},
            ]},
        },
    });
    await sending;
    const answer = chat.messages.at(-1)[1];
    assert.match(answer, /DEMO · lines 8–11 · 4 rows returned/);
    assert.match(answer, /DEMO · no rows returned/);
    assert.match(answer, /Repeated lookups stopped adding new evidence/);
    assert.match(answer, /fallback did not produce a verified partial answer/);
    assert.match(answer, /reviewer could not verify the enclosing condition/);
    assert.doesNotMatch(answer, /Generic failure/);
});

test('a supported partial answer remains visible in the chat', async () => {
    const chat = page();
    chat.get('chat-input').value = 'Compare A and B';
    const sending = chat.send();
    const answer = 'A assigns 8. B remains unverified.';
    chat.requests[0].resolve({answer, debug: {
        execution_strategy: 'model_led_investigation', answer_status: 'partial',
    }});
    await sending;
    assert.equal(chat.messages.at(-1)[1], answer);
});

test('batch dialog counts nonblank lines and preserves an unsubmitted draft', () => {
    const {get, requests} = page();
    get('open-batch-btn').emit('click');
    assert.equal(get('batch-dialog').open, true);
    assert.equal(get('batch-run-btn').disabled, true);
    get('batch-input').value = '  First?  \r\n\r\nSecond?\n ';
    get('batch-input').emit('input');
    assert.equal(get('batch-count').textContent, '2 questions');
    assert.equal(get('batch-run-btn').disabled, false);
    get('batch-cancel-btn').emit('click');
    assert.equal(get('batch-dialog').open, false);
    assert.equal(requests.length, 0);
    get('open-batch-btn').emit('click');
    assert.equal(get('batch-count').textContent, '2 questions');
});

test('50 pasted questions appear as ordinary chat turns in order, one request at a time', async () => {
    const {get, requests, messages} = page();
    const questions = Array.from({length: 50}, (_, i) => `Question ${i + 1}?`);
    get('chat-input').value = 'Keep my normal draft';
    get('open-batch-btn').emit('click');
    get('batch-input').value = questions.join('\r\n\r\n');
    get('batch-input').emit('input');
    get('batch-form').emit('submit');
    assert.equal(get('batch-dialog').open, false);
    assert.equal(get('batch-input').value, '');
    assert.equal(get('chat-input').value, 'Keep my normal draft');
    for (const [i, question] of questions.entries()) {
        assert.equal(requests.length, i + 1);
        assert.equal(requests[i].message, question);
        assert.deepEqual([...messages[i * 2]], ['user', question]);
        requests[i].resolve({answer: `Answer ${i + 1}`});
        await tick();
        assert.deepEqual([...messages[i * 2 + 1]], ['assistant', `Answer ${i + 1}`]);
    }
    assert.equal(get('queue-bar').hidden, true);
    assert.equal(get('stop-btn').hidden, true);
});

test('batch added during a normal chat shares its queue; Stop discards remaining questions', async () => {
    const {get, requests, messages, send, stop} = page();
    get('chat-input').value = 'Current question';
    const running = send();
    get('open-batch-btn').emit('click');
    get('batch-input').value = 'Queued one\nQueued two';
    get('batch-form').emit('submit');
    assert.equal(requests.length, 1);
    assert.equal(get('queue-status').textContent, '2 questions queued');
    requests[0].resolve({answer: 'First answer'});
    await tick();
    assert.equal(requests[1].message, 'Queued one');
    await stop();
    await running;
    assert.equal(requests.length, 2);
    assert.equal(get('queue-bar').hidden, true);
    assert.ok(messages.some(([, text]) => text === '1 queued question cancelled.'));
});

const connectionError = () => Object.assign(new Error('The browser could not reach the RAG API.'), {name: 'RagConnectionError'});

test('a dropped connection recovers the finished answer instead of reporting an error', async () => {
    const chat = page();
    const replies = [{status: 'running'}, {answer: 'Recovered answer', sources: [], execution_mode: 'investigation'}];
    chat.setResults(() => Promise.resolve(replies.shift()));
    chat.get('chat-input').value = 'A long question';
    const sending = chat.send();
    chat.requests[0].reject(connectionError());
    await tick();
    assert.equal(chat.resultRequests.length, 1);
    assert.match(chat.resultRequests[0], /^\/api\/chat\/result\/[^/]+$/);
    chat.fireTimers();
    await sending;
    assert.equal(chat.resultRequests.length, 2);
    assert.ok(chat.messages.some(([, text]) => text === 'Recovered answer'));
    assert.ok(!chat.messages.some(([, text]) => /Connection error/.test(text)));
});

test('when the server has no answer for the request the original connection error is shown', async () => {
    const chat = page();
    chat.get('chat-input').value = 'A question';
    const sending = chat.send();
    chat.requests[0].reject(connectionError());
    await sending;
    assert.equal(chat.resultRequests.length, 1);
    assert.ok(chat.messages.some(([, text]) => /Connection error/.test(text)));
});

test('Stop ends the recovery wait and discards the answer', async () => {
    const chat = page();
    chat.setResults(() => Promise.reject(connectionError()));
    chat.get('chat-input').value = 'A question';
    const sending = chat.send();
    chat.requests[0].reject(connectionError());
    await tick();
    chat.stop();
    await sending;
    assert.ok(chat.messages.some(([, text]) => /Stopped/.test(text)));
    assert.ok(!chat.messages.some(([, text]) => /Connection error/.test(text)));
});

test('a request reported finished that never yields an answer is given up after a few polls', async () => {
    const chat = page();
    chat.setResults(() => Promise.resolve({status: 'finished'}));
    chat.get('chat-input').value = 'A question';
    const sending = chat.send();
    chat.requests[0].reject(connectionError());
    let done = false;
    sending.then(() => { done = true; });
    for (let round = 0; round < 12 && !done; round += 1) {
        await tick();
        chat.fireTimers();
    }
    await sending;
    assert.ok(chat.resultRequests.length >= 4 && chat.resultRequests.length <= 6, String(chat.resultRequests.length));
    assert.ok(chat.messages.some(([, text]) => /Connection error/.test(text)));
});

test('opt-in live thinking is shown as plain text, appended by offset and labelled unverified', async () => {
    const chat = page();
    chat.setProgress({events: [], thought: {text: 'Checking the calls of <b>DEMO</b>.', total: 33, truncated: false}});
    const activity = chat.activity();
    await tick();
    const content = activity.element.children[1];
    const block = content.children.find(child => child.className === 'activity-thinking');
    assert.equal(block.hidden, false);
    assert.match(block.children[0].textContent, /unverified/i);
    const note = content.children.find(child => child.className === 'activity-note');
    assert.match(note.textContent, /live thinking/);
    assert.doesNotMatch(note.textContent, /not private model reasoning/);
    const body = block.children[1];
    assert.equal(body.textContent, 'Checking the calls of <b>DEMO</b>.');
    assert.equal(body.innerHTML, undefined);
    chat.setProgress({events: [], thought: {text: ' Now the copybooks.', total: 52, truncated: false}});
    chat.fireTimers();
    await tick();
    assert.match(chat.progressRequests.at(-1), /after=0&thought_after=33$/);
    assert.equal(body.textContent, 'Checking the calls of <b>DEMO</b>. Now the copybooks.');
    activity.destroy();
});

test('without thinking the block stays hidden', async () => {
    const chat = page();
    chat.setProgress({events: []});
    const activity = chat.activity();
    await tick();
    const block = activity.element.children[1].children.find(child => child.className === 'activity-thinking');
    assert.equal(block.hidden, true);
    const note = activity.element.children[1].children.find(child => child.className === 'activity-note');
    assert.match(note.textContent, /not private model reasoning/);
    activity.destroy();
});
