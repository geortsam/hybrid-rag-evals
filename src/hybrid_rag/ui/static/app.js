// Hybrid RAG UI: ask a question, stream the verified sentences, and tie each sentence to
// the passage it cites.
//
// Everything that comes from the server is inserted as text, never as HTML: passages are
// quoted from documents, and documents can be untrusted.
"use strict";

(function () {
  const config = readConfig();
  const byId = (id) => document.getElementById(id);
  const ui = {
    form: byId("ask-form"),
    question: byId("question"),
    askButton: byId("ask-button"),
    newConversation: byId("new-conversation"),
    earlier: byId("earlier"),
    turns: byId("turns"),
    searchedAs: byId("searched-as"),
    progress: byId("progress"),
    stream: byId("opt-stream"),
    community: byId("opt-community"),
    examples: byId("examples"),
    exampleList: byId("example-list"),
    result: byId("result"),
    asked: byId("asked"),
    phase: byId("phase"),
    answer: byId("answer"),
    abstention: byId("abstention"),
    failure: byId("failure"),
    checks: byId("checks"),
    trace: byId("trace"),
    stages: byId("stages"),
    traceFoot: byId("trace-foot"),
    threads: byId("threads"),
    searches: byId("searches"),
    searchList: byId("search-list"),
    sources: byId("sources"),
    sourcesEmpty: byId("sources-empty"),
    status: byId("status"),
    statusText: byId("status-text"),
    keyButton: byId("key-button"),
    themeToggle: byId("theme-toggle"),
    dialog: byId("key-dialog"),
    keyForm: byId("key-form"),
    keyWhy: byId("key-why"),
    keyInput: byId("key-input"),
    keyRemember: byId("key-remember"),
    keyForget: byId("key-forget"),
    keyCancel: byId("key-cancel"),
    footVersion: byId("foot-version"),
  };
  const SVG = "http://www.w3.org/2000/svg";
  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
  const systemDark = window.matchMedia("(prefers-color-scheme: dark)");
  const CITATION = /\s*\[([^[\]\s]{1,256}:[^[\]\s]{1,256})\]/g;
  const LIST_ITEM = /^\s*(?:([-*+•])|(\d{1,3}[.)]))\s+/;

  let state = null; // the question in progress, or the last one
  let pendingQuestion = null; // asked before an API key was entered
  // Finished turns, oldest first. Each question after the first is sent with them, so the
  // server can rewrite a follow-up ("and the cheaper one?") into a standalone question.
  let conversation = [];
  const MAX_TURNS = 8;
  const PLACEHOLDER = ui.question.getAttribute("placeholder");

  function readConfig() {
    const defaults = {
      title: "Hybrid RAG",
      version: "",
      auth_required: false,
      example_questions: [],
      min_rerank_score: null,
      include_community_default: false,
    };
    try {
      return Object.assign(defaults, JSON.parse(document.getElementById("ui-config").textContent));
    } catch (e) {
      return defaults;
    }
  }

  // ---- small helpers -------------------------------------------------------------------

  function h(tag, props, ...children) {
    const node = document.createElement(tag);
    for (const [name, value] of Object.entries(props || {})) {
      if (value === null || value === undefined || value === false) continue;
      if (name === "class") node.className = value;
      else node.setAttribute(name, value === true ? "" : String(value));
    }
    for (const child of children) {
      if (child === null || child === undefined || child === false) continue;
      node.append(child instanceof Node ? child : String(child));
    }
    return node;
  }

  const storage = {
    get(area, key) {
      try {
        return window[area].getItem(key);
      } catch (e) {
        return null;
      }
    },
    set(area, key, value) {
      try {
        window[area].setItem(key, value);
      } catch (e) {
        /* storage blocked: keep it for this page only */
      }
    },
    remove(area, key) {
      try {
        window[area].removeItem(key);
      } catch (e) {
        /* nothing stored */
      }
    },
  };

  const integer = new Intl.NumberFormat();
  const two = (x) => Number(x).toFixed(2);
  const plural = (n, one, many) => `${integer.format(n)} ${n === 1 ? one : many}`;
  function duration(ms) {
    if (ms < 1) return "<1 ms";
    if (ms < 1000) return `${Math.round(ms)} ms`;
    return `${(ms / 1000).toFixed(ms < 10000 ? 2 : 1)} s`;
  }
  function joinWords(words) {
    if (words.length < 2) return words.join("");
    return `${words.slice(0, -1).join(", ")} and ${words[words.length - 1]}`;
  }
  const keyOf = (c) => `${c.doc_id}:${c.chunk_id}`;
  const motion = () => !reducedMotion.matches;

  // ---- theme ---------------------------------------------------------------------------

  function currentTheme() {
    const chosen = document.documentElement.getAttribute("data-theme");
    return chosen || (systemDark.matches ? "dark" : "light");
  }

  function labelThemeToggle() {
    const label = currentTheme() === "dark" ? "Switch to light mode" : "Switch to night mode";
    ui.themeToggle.setAttribute("aria-label", label);
    ui.themeToggle.title = label;
  }

  ui.themeToggle.addEventListener("click", () => {
    const next = currentTheme() === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    storage.set("localStorage", "hrag-theme", next);
    labelThemeToggle();
  });
  systemDark.addEventListener("change", labelThemeToggle);

  // ---- API key -------------------------------------------------------------------------

  const KEY_NAME = "hrag-api-key";
  let pageKey = null; // fallback when storage is blocked

  function apiKey() {
    return (
      pageKey ||
      storage.get("sessionStorage", KEY_NAME) ||
      storage.get("localStorage", KEY_NAME)
    );
  }

  function saveKey(key, remember) {
    pageKey = key;
    storage.set("sessionStorage", KEY_NAME, key);
    if (remember) storage.set("localStorage", KEY_NAME, key);
    else storage.remove("localStorage", KEY_NAME);
    updateKeyButton();
  }

  function forgetKey() {
    pageKey = null;
    storage.remove("sessionStorage", KEY_NAME);
    storage.remove("localStorage", KEY_NAME);
    updateKeyButton();
  }

  function updateKeyButton() {
    ui.keyButton.hidden = !config.auth_required && !apiKey();
    const missing = config.auth_required && !apiKey();
    ui.keyButton.classList.toggle("needs", missing);
    ui.keyButton.textContent = missing ? "Add API key" : "API key";
  }

  function openKeyDialog(message, warn) {
    ui.keyWhy.textContent =
      message || "This server asks for an API key with the query scope.";
    ui.keyWhy.classList.toggle("warn", Boolean(warn));
    ui.keyInput.value = "";
    ui.keyRemember.checked = Boolean(storage.get("localStorage", KEY_NAME));
    ui.keyForget.hidden = !apiKey();
    if (!ui.dialog.open) ui.dialog.showModal();
    ui.keyInput.focus();
  }

  ui.keyButton.addEventListener("click", () => openKeyDialog());
  ui.keyCancel.addEventListener("click", () => {
    pendingQuestion = null;
    ui.dialog.close();
  });
  ui.keyForget.addEventListener("click", () => {
    forgetKey();
    ui.dialog.close();
  });
  ui.keyForm.addEventListener("submit", (event) => {
    const key = ui.keyInput.value.trim();
    if (!key) {
      event.preventDefault();
      ui.keyInput.focus();
      return;
    }
    saveKey(key, ui.keyRemember.checked);
    const retry = pendingQuestion;
    pendingQuestion = null;
    if (retry) setTimeout(() => ask(retry), 0);
  });

  // ---- index status --------------------------------------------------------------------

  async function refreshStatus() {
    try {
      const res = await fetch("/readyz", { headers: { accept: "application/json" } });
      const data = await res.json().catch(() => ({}));
      if (res.ok && data.status === "ready") {
        const model = (data.embedding_space && data.embedding_space.model) || "the active model";
        let text = `Ready: ${plural(data.chunks || 0, "passage", "passages")} indexed with ${model}`;
        const waiting = data.ingest_queue && (data.ingest_queue.queued || 0) + (data.ingest_queue.running || 0);
        if (waiting) text += `, ${plural(waiting, "ingest job", "ingest jobs")} in progress`;
        ui.status.className = "status ready";
        ui.statusText.textContent = text;
      } else {
        ui.status.className = "status down";
        ui.statusText.textContent =
          data.error === "no_embedder_for_active_space"
            ? "Not ready: this server can't embed questions for the active index"
            : "Not ready: the document store isn't answering";
      }
    } catch (e) {
      ui.status.className = "status down";
      ui.statusText.textContent = "The server can't be reached";
    }
  }

  // ---- asking --------------------------------------------------------------------------

  function newState(question) {
    return {
      question,
      controller: new AbortController(),
      started: performance.now(),
      firstSentenceMs: null,
      sources: [],
      byKey: new Map(),
      subqueries: [],
      sentences: [],
      block: null,
      revised: false,
      finished: false, // the server sent its final word
      done: false, // the request is over, however it ended
    };
  }

  ui.form.addEventListener("submit", (event) => {
    event.preventDefault();
    if (state && !state.done) {
      stop();
      return;
    }
    const question = ui.question.value.trim();
    if (!question) {
      ui.question.focus();
      return;
    }
    ask(question);
  });

  ui.question.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      ui.form.requestSubmit();
    }
  });

  document.addEventListener("keydown", (event) => {
    if (ui.dialog.open) return;
    const typing = event.target.closest && event.target.closest("textarea, input, select");
    if (event.key === "/" && !typing) {
      event.preventDefault();
      ui.question.focus();
    } else if (event.key === "Escape" && state && !state.done) {
      stop();
    }
  });

  function stop() {
    if (state && !state.done) state.controller.abort();
  }

  // ---- conversation --------------------------------------------------------------------

  // The turns above the answer on screen: all of them while a new question is open.
  function renderEarlier(count) {
    const items = conversation.slice(0, count).map((turn) =>
      h(
        "li",
        { class: "turn" },
        h("p", { class: "turn-q" }, turn.question),
        h("p", { class: "turn-a" }, turn.answer.replace(CITATION, ""))
      )
    );
    ui.turns.replaceChildren(...items);
    ui.earlier.hidden = !items.length;
    updateConversationControls();
  }

  function updateConversationControls() {
    const ongoing = conversation.length > 0;
    ui.newConversation.hidden = !ongoing;
    ui.question.setAttribute(
      "placeholder",
      ongoing ? "Ask a follow-up, or start a new conversation" : PLACEHOLDER
    );
  }

  function remember(s, response) {
    conversation.push({
      question: s.question,
      standalone: response.standalone_question || null,
      answer: (response.answer.text || "").slice(0, 4000),
    });
    conversation = conversation.slice(-MAX_TURNS);
    updateConversationControls();
    // The question now heads the answer; clear the box for the next one, unless it was
    // already changed while the answer was being written.
    if (ui.question.value.trim() === s.question) ui.question.value = "";
  }

  ui.newConversation.addEventListener("click", () => {
    stop();
    conversation = [];
    state = null;
    setBusy(false);
    renderEarlier(0);
    clearLit();
    ui.result.hidden = true;
    showExamples();
    history.replaceState(null, "", location.pathname);
    ui.question.value = "";
    ui.question.focus();
  });

  function showSearchedAs(s, standalone) {
    const differs = standalone && standalone.trim() !== s.question.trim();
    ui.searchedAs.hidden = !differs;
    ui.searchedAs.textContent = differs ? `Searched as “${standalone}”` : "";
  }

  function setBusy(busy) {
    ui.askButton.textContent = busy ? "Stop" : "Ask";
    ui.askButton.classList.toggle("stop", busy);
    ui.progress.classList.toggle("on", busy);
  }

  function setPhase(text, ok) {
    ui.phase.replaceChildren(ok ? h("span", { class: "ok" }, text) : text);
  }

  function requestHeaders() {
    const headers = {
      "content-type": "application/json",
      accept: "application/json, text/event-stream",
    };
    const key = apiKey();
    if (key) headers.authorization = `Bearer ${key}`;
    return headers;
  }

  async function ask(question) {
    if (config.auth_required && !apiKey()) {
      pendingQuestion = question;
      openKeyDialog("Add an API key to ask questions on this server.");
      return;
    }
    if (state && !state.done) state.controller.abort();
    const s = (state = newState(question));
    ui.examples.hidden = true; // the brand link brings them back
    // A link to the question: the fragment never reaches the server or its access log.
    history.replaceState(null, "", `#q=${encodeURIComponent(question)}`);
    renderEarlier(conversation.length);
    resetResult(question);
    setBusy(true);
    const earlier = conversation.map((turn) => ({
      question: turn.standalone || turn.question,
      answer: turn.answer,
    }));
    const body = JSON.stringify({
      question,
      include_community: ui.community.checked,
      include_trace: true,
      ...(earlier.length ? { history: earlier } : {}),
    });
    try {
      if (ui.stream.checked) await askStreaming(s, body);
      else await askPlain(s, body);
    } catch (error) {
      if (s !== state) return;
      if (error && error.name === "AbortError") {
        removeCaret();
        setPhase(
          s.sentences.length
            ? "Stopped. The answer above is incomplete."
            : "Stopped before an answer was written."
        );
      } else {
        showFailure(
          "The server can't be reached",
          "The request didn't get through. Check that the server is running, then ask again."
        );
      }
    } finally {
      if (s === state) {
        s.done = true;
        setBusy(false);
      }
    }
  }

  async function askPlain(s, body) {
    const res = await fetch("/v1/query", {
      method: "POST",
      headers: requestHeaders(),
      body,
      signal: s.controller.signal,
    });
    if (!res.ok) return httpFailure(s, res);
    const response = await res.json();
    if (s !== state) return;
    setSources(s, response.sources, response.subqueries);
    finish(s, response);
  }

  async function askStreaming(s, body) {
    const res = await fetch("/v1/query/stream", {
      method: "POST",
      headers: requestHeaders(),
      body,
      signal: s.controller.signal,
    });
    if (!res.ok) return httpFailure(s, res);
    const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
    const boundary = /\r?\n\r?\n/;
    let buffer = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += value;
      let match;
      while ((match = boundary.exec(buffer))) {
        const block = buffer.slice(0, match.index);
        buffer = buffer.slice(match.index + match[0].length);
        if (s !== state) return;
        handleEvent(s, parseEvent(block));
      }
    }
    if (s === state && !s.finished) {
      removeCaret();
      showFailure(
        "The answer stopped early",
        "The connection closed before the answer was complete. Ask again."
      );
    }
  }

  function parseEvent(block) {
    let event = "message";
    const data = [];
    for (const line of block.split(/\r?\n/)) {
      if (!line || line.startsWith(":")) continue;
      const colon = line.indexOf(":");
      const field = colon === -1 ? line : line.slice(0, colon);
      let value = colon === -1 ? "" : line.slice(colon + 1);
      if (value.startsWith(" ")) value = value.slice(1);
      if (field === "event") event = value;
      else if (field === "data") data.push(value);
    }
    return { event, data: data.join("\n") };
  }

  function handleEvent(s, { event, data }) {
    let payload;
    try {
      payload = data ? JSON.parse(data) : {};
    } catch (e) {
      return;
    }
    if (event === "retrieval") {
      showSearchedAs(s, payload.standalone_question);
      setSources(s, payload.sources, payload.subqueries);
      const found = plural(payload.sources.length, "passage", "passages");
      setPhase(payload.generating ? `Found ${found}. Writing the answer` : `Found ${found}`);
      if (payload.generating) placeCaret(s);
    } else if (event === "sentence") {
      if (s.firstSentenceMs === null) s.firstSentenceMs = performance.now() - s.started;
      appendSentence(s, payload, true);
      placeCaret(s);
    } else if (event === "revised") {
      s.revised = true;
      renderAnswer(s, payload.answer);
      placeCaret(s);
    } else if (event === "done") {
      finish(s, payload);
    } else if (event === "error") {
      s.finished = true;
      removeCaret();
      showFailure(
        payload.error === "upstream_model_unavailable"
          ? "The model stopped answering"
          : "The answer couldn't be finished",
        payload.detail || "Something failed after the answer started. Ask again."
      );
    }
  }

  async function httpFailure(s, res) {
    let data = {};
    try {
      data = await res.json();
    } catch (e) {
      /* not JSON */
    }
    if (s !== state) return;
    let detail = "";
    if (typeof data.detail === "string") detail = data.detail;
    else if (Array.isArray(data.detail)) detail = data.detail.map((d) => d.msg).join("; ");
    const status = res.status;
    if (status === 401) {
      pendingQuestion = s.question;
      showFailure("This server needs a valid API key", "Add a key with the query scope, then ask again.", {
        label: "Add API key",
        run: () => openKeyDialog(),
      });
      openKeyDialog(
        apiKey()
          ? "The server didn't accept this key. It may have been revoked."
          : "This server asks for an API key with the query scope.",
        Boolean(apiKey())
      );
    } else if (status === 403) {
      showFailure("This key can't ask questions", "It needs the query scope. Ask for a key that has it.");
    } else if (status === 429) {
      const wait = res.headers.get("retry-after");
      const who = apiKey() ? "this key" : "now";
      showFailure(
        `Too many questions for ${who}`,
        wait ? `The rate limit is used up. Try again in ${wait} s.` : "The rate limit is used up. Try again shortly."
      );
    } else if (status === 422) {
      showFailure("The question wasn't accepted", detail || "Check its length and try again.");
    } else if (status === 503) {
      showFailure(
        "The answer service is unavailable",
        detail || "A model or the document store didn't respond. Try again shortly."
      );
    } else {
      showFailure("The question couldn't be answered", `The server replied with status ${status}${data.error ? ` (${data.error})` : ""}.`);
    }
    setPhase("");
  }

  // ---- result: reset, answer, abstention, failure ----------------------------------------

  function resetResult(question) {
    clearLit();
    ui.result.classList.remove("pinned");
    ui.result.hidden = false;
    ui.asked.textContent = question;
    ui.searchedAs.hidden = true;
    ui.answer.replaceChildren();
    for (const panel of [ui.abstention, ui.failure, ui.checks]) {
      panel.hidden = true;
      panel.replaceChildren();
    }
    ui.trace.hidden = true;
    ui.trace.open = false;
    ui.stages.replaceChildren();
    ui.traceFoot.replaceChildren();
    ui.sources.replaceChildren();
    ui.sourcesEmpty.hidden = true;
    ui.searches.hidden = true;
    setPhase("Searching the documents");
    const top = ui.result.getBoundingClientRect().top;
    if (top > window.innerHeight * 0.55) {
      ui.result.scrollIntoView({ block: "start", behavior: motion() ? "smooth" : "auto" });
    }
  }

  // Answers may use **bold** and `code`; render those two, as elements around text nodes.
  function inlineMarkdown(text) {
    const nodes = [];
    const pattern = /\*\*([^*\n]+)\*\*|`([^`\n]+)`/g;
    let last = 0;
    let match;
    while ((match = pattern.exec(text))) {
      if (match.index > last) nodes.push(text.slice(last, match.index));
      nodes.push(match[1] !== undefined ? h("strong", null, match[1]) : h("code", null, match[2]));
      last = match.index + match[0].length;
    }
    if (last < text.length) nodes.push(text.slice(last));
    return nodes;
  }

  function cleanSentence(text) {
    return inlineMarkdown(text.replace(CITATION, ""));
  }

  // Chunks start with their section heading, which the source's trail already shows.
  function passageText(text) {
    const lines = text.replace(/\r/g, "").split("\n");
    while (lines.length && (/^\s*$/.test(lines[0]) || /^#{1,6}\s/.test(lines[0]))) lines.shift();
    return lines
      .map((line) => line.replace(/^#{1,6}\s+/, ""))
      .join("\n")
      .replace(/\n{3,}/g, "\n\n")
      .trim();
  }

  function startBlock(s, text, separator) {
    const item = LIST_ITEM.exec(text);
    const newLine = !s.block || separator.includes("\n") || item;
    if (newLine) {
      s.block = h("p", { class: item ? (item[2] ? "item numbered" : "item") : null });
      ui.answer.append(s.block);
    } else if (separator) {
      s.block.append(separator);
    }
    // A bullet's marker is drawn by CSS; a number stays part of the text.
    return item && item[1] ? text.slice(item[0].length) : text;
  }

  function appendSentence(s, sentence, fresh) {
    const index = s.sentences.length;
    const keys = [...new Set((sentence.citations || []).map(keyOf))];
    const text = startBlock(s, sentence.text, sentence.separator || (index ? " " : ""));
    const span = h("span", { class: fresh && motion() ? "s fresh" : "s" }, ...cleanSentence(text));
    for (const key of keys) span.append(citeButton(s, key, index));
    span.addEventListener("mouseenter", () => light(s, { sentence: index }));
    span.addEventListener("mouseleave", () => clearLit());
    s.block.append(span);
    s.sentences.push({ el: span, keys });
  }

  function citeButton(s, key, sentenceIndex) {
    const rank = s.byKey.get(key);
    const source = rank ? s.sources[rank - 1] : null;
    const where = source ? [source.title, ...sectionTrail(source)].join(", ") : key;
    const button = h(
      "button",
      {
        type: "button",
        class: rank ? "cite" : "cite unknown",
        "data-key": key,
        title: key,
        "aria-label": rank ? `Source ${rank}: ${where}` : `Source ${key}, not among the passages shown`,
      },
      rank ? String(rank) : "?"
    );
    button.addEventListener("click", (event) => {
      event.stopPropagation();
      if (rank) showSource(rank);
    });
    button.addEventListener("focus", () => light(s, { sentence: sentenceIndex }));
    button.addEventListener("blur", () => clearLit());
    return button;
  }

  // The `done` body and plain responses carry sentences without separators; recover them
  // from where each sentence sits in the answer text.
  function withSeparators(answer) {
    const sentences = answer.sentences && answer.sentences.length
      ? answer.sentences
      : answer.text
        ? [{ text: answer.text, citations: answer.citations || [] }]
        : [];
    let at = 0;
    return sentences.map((sentence, index) => {
      const found = answer.text ? answer.text.indexOf(sentence.text, at) : -1;
      let separator = index ? " " : "";
      if (found !== -1) {
        const gap = answer.text.slice(at, found);
        if (index) separator = gap.includes("\n") ? "\n" : gap ? " " : "";
        at = found + sentence.text.length;
      }
      return { text: sentence.text, citations: sentence.citations || [], separator };
    });
  }

  function renderAnswer(s, answer) {
    ui.answer.replaceChildren();
    s.sentences = [];
    s.block = null;
    for (const sentence of withSeparators(answer)) appendSentence(s, sentence, false);
  }

  let caret = null;
  function placeCaret(s) {
    if (!caret) caret = h("span", { class: "caret", "aria-hidden": "true" });
    (s.block || ui.answer).append(caret);
  }
  function removeCaret() {
    if (caret) caret.remove();
  }

  function finish(s, response) {
    s.finished = true;
    removeCaret();
    showSearchedAs(s, response.standalone_question);
    remember(s, response);
    if (response.standalone_question) {
      // The rewritten question stands on its own, so it makes the better link.
      history.replaceState(null, "", `#q=${encodeURIComponent(response.standalone_question)}`);
    }
    setSources(s, response.sources, response.subqueries);
    const answer = response.answer;
    const elapsed = performance.now() - s.started;
    if (answer.abstained) {
      ui.answer.replaceChildren();
      s.sentences = [];
      showAbstention(answer.abstention_reason, response);
      setPhase(`No answer, decided in ${duration(elapsed)}`);
    } else {
      renderAnswer(s, answer);
      let phase = `Answered in ${duration(elapsed)}`;
      if (s.firstSentenceMs !== null) phase += `, first sentence after ${duration(s.firstSentenceMs)}`;
      setPhase(phase, true);
      if (s.revised || (response.verification && response.verification.repaired)) {
        ui.answer.prepend(
          h("p", { class: "revised-note" }, "Revised by a second pass that added missing citations.")
        );
      }
    }
    renderChecks(s, response);
    renderTrace(s, response.trace);
    pinAnswer();
    revealThreads(s);
  }

  const ABSTENTIONS = {
    no_candidates: [
      "Nothing in the documents matches this question",
      () => "No passage was found for it, so there was nothing to answer from.",
    ],
    low_retrieval_confidence: [
      "The documents don't cover this",
      (r) =>
        `The closest passage scored ${two(r.retrieval_confidence)} for relevance` +
        (config.min_rerank_score !== null ? `, below the ${two(config.min_rerank_score)} needed to answer` : "") +
        ", so no answer was written rather than a guess.",
    ],
    model_abstained: [
      "The passages don't answer this",
      () => "The model read the passages it was given and found no answer in them.",
    ],
    citation_verification_failed: [
      "The answer couldn't be tied to its sources",
      () => "The draft answer cited no passage it was shown, so it was withheld.",
    ],
  };

  function showAbstention(reason, response) {
    const [title, explain] = ABSTENTIONS[reason] || [
      "No answer",
      () => "The documents don't support an answer to this question.",
    ];
    const hint = response.sources.length
      ? "The passages that came closest are listed alongside. Try the words the documents would use, or ask about something they cover."
      : "Try the words the documents would use, or ask about something they cover.";
    ui.abstention.replaceChildren(h("h3", null, title), h("p", null, explain(response)), h("p", null, hint));
    ui.abstention.hidden = false;
  }

  function showFailure(title, detail, action) {
    removeCaret();
    ui.failure.replaceChildren(h("h3", null, title), h("p", null, detail));
    if (action) {
      const button = h("button", { type: "button", class: "quiet" }, action.label);
      button.addEventListener("click", action.run);
      ui.failure.append(button);
    }
    ui.failure.hidden = false;
    setPhase("");
  }

  // ---- checks and trace ----------------------------------------------------------------

  function meter(value, threshold, small) {
    const node = h("span", { class: small ? "meter small" : "meter", "aria-hidden": "true" });
    const fill = h("span", { class: "meter-fill" });
    fill.style.setProperty("--v", String(Math.max(0, Math.min(1, value))));
    node.append(fill);
    if (threshold !== null && threshold !== undefined) {
      const tick = h("span", { class: "meter-tick" });
      tick.style.setProperty("--t", String(Math.max(0, Math.min(1, threshold))));
      node.append(tick);
    }
    return node;
  }

  const COMPONENTS = { dense: "vector search", lexical: "keyword search", rerank: "the reranker" };

  function renderChecks(s, response) {
    const rows = [];
    const add = (term, warn, ...detail) => rows.push(h("dt", null, term), h("dd", { class: warn ? "warn" : null }, ...detail));
    const confidence = response.retrieval_confidence;
    if (typeof confidence === "number" && response.sources.length) {
      const threshold = config.min_rerank_score;
      add(
        "Best passage",
        false,
        meter(confidence, threshold),
        `Relevance ${two(confidence)}` + (threshold !== null ? `; answering needs ${two(threshold)}` : "")
      );
    }
    const v = response.verification;
    if (v && !response.answer.abstained) {
      let text =
        v.kept_sentences === 1
          ? "The sentence cites a passage it was shown"
          : `All ${integer.format(v.kept_sentences)} sentences cite passages they were shown`;
      if (v.dropped_sentences) text += `; ${plural(v.dropped_sentences, "sentence was", "sentences were")} removed for citing none`;
      add("Citations", Boolean(v.dropped_sentences), text);
      if (v.removed_citations && v.removed_citations.length) {
        add("Removed", true, `${plural(v.removed_citations.length, "citation", "citations")} to passages the model wasn't shown`);
      }
    }
    if (response.degraded && response.degraded.length) {
      add("Degraded", true, `Answered without ${joinWords(response.degraded.map((d) => COMPONENTS[d] || d))}`);
    }
    const community = response.sources.filter((x) => x.cited && x.trust === "community").length;
    if (community) {
      add("Unverified", true, `${plural(community, "cited passage comes", "cited passages come")} from community pages`);
    }
    ui.checks.replaceChildren(...rows);
    ui.checks.hidden = rows.length === 0;
  }

  const STAGES = [
    ["decompose", "Split the question", true],
    ["embed_query", "Embed the question", false],
    ["retrieve_dense", "Vector search", false],
    ["retrieve_lexical", "Keyword search", false],
    ["fuse", "Combine the rankings", false],
    ["rerank", "Rerank the passages", false],
    ["generate", "Write the answer", true],
    ["verify_citations", "Check the citations", false],
    ["repair_citations", "Repair the citations", true],
  ];

  function shortModel(name) {
    return name.includes("/") ? name.slice(name.lastIndexOf("/") + 1) : name;
  }

  function renderTrace(s, trace) {
    if (!trace || !trace.timings || !trace.timings.length) return;
    const total = Math.max(trace.total_ms || 0, 1);
    const groups = new Map();
    for (const t of trace.timings) {
      const g = groups.get(t.stage) || { count: 0, longest: 0 };
      g.count += 1;
      g.longest = Math.max(g.longest, t.duration_ms);
      groups.set(t.stage, g);
    }
    const items = [];
    for (const [stage, label, model] of STAGES) {
      const g = groups.get(stage);
      if (!g) continue;
      const bar = h("span");
      bar.style.setProperty("--w", String(Math.min(1, g.longest / total)));
      items.push(
        h(
          "li",
          { class: model ? "model" : null },
          h("span", { class: "stage-name" }, label, g.count > 1 ? h("small", null, ` (${g.count} at once, longest shown)`) : null),
          h("span", { class: "stage-bar", "aria-hidden": "true" }, bar),
          h("span", { class: "stage-ms" }, duration(g.longest))
        )
      );
    }
    ui.stages.replaceChildren(...items);
    const perModel = new Map();
    for (const u of trace.usage || []) {
      const m = perModel.get(u.model) || { calls: 0, input: 0, output: 0, searches: 0 };
      m.calls += 1;
      m.input += u.prompt_tokens || 0;
      m.output += u.completion_tokens || 0;
      m.searches += u.search_units || 0;
      perModel.set(u.model, m);
    }
    const usage = [];
    for (const [model, m] of perModel) {
      const calls = m.calls > 1 ? ` in ${m.calls} calls` : "";
      if (m.searches) usage.push(`${shortModel(model)}: ${plural(m.searches, "search", "searches")}`);
      else if (m.input || m.output) {
        usage.push(`${shortModel(model)}: ${integer.format(m.input)} tokens in, ${integer.format(m.output)} out${calls}`);
      }
    }
    let cost = "";
    if (trace.cost && trace.cost.usd > 0) {
      cost = `; cost $${trace.cost.usd.toFixed(trace.cost.usd < 0.01 ? 4 : 3)}`;
      if (!trace.cost.priced) cost += ", with some calls unpriced";
    } else if (trace.cost) {
      cost = "; no billable calls";
    }
    const lines = [`Total on the server ${duration(trace.total_ms)}${cost}.`];
    if (usage.length) lines.push(`${usage.join("; ")}.`);
    ui.traceFoot.replaceChildren(...lines.flatMap((line, i) => (i ? [h("br"), line] : [line])));
    ui.trace.hidden = false;
  }

  // ---- sources -------------------------------------------------------------------------

  function sectionTrail(source) {
    const trail = [...(source.section_path || [])];
    if (trail.length && trail[0] === source.title) trail.shift();
    return trail;
  }

  function setSources(s, sources, subqueries) {
    s.sources = sources || [];
    s.byKey = new Map(s.sources.map((source, i) => [keyOf(source), i + 1]));
    s.subqueries = subqueries || [];
    const many = s.subqueries.length > 1;
    ui.searchList.replaceChildren(
      ...s.subqueries.map((query, i) =>
        h("li", null, query, i === 0 && query === s.question ? h("span", { class: "whole" }, " (the whole question)") : null)
      )
    );
    ui.searches.hidden = !many;
    ui.sources.replaceChildren(...s.sources.map((source, i) => sourceItem(s, source, i + 1, many)));
    ui.sourcesEmpty.hidden = s.sources.length > 0;
  }

  function sourceItem(s, source, rank, many) {
    const key = keyOf(source);
    const classes = ["src"];
    if (s.finished) classes.push(source.cited ? "cited" : "uncited");
    const item = h("li", { class: classes.join(" "), id: `src-${rank}`, "data-key": key, tabindex: "-1" });
    const trail = sectionTrail(source);
    const where = h(
      "p",
      { class: "src-where" },
      h("span", { class: "src-title" }, source.title),
      trail.length ? h("span", { class: "src-path" }, trail.join(" › ")) : null
    );
    const shown = passageText(source.text);
    const text = h("p", { class: "src-text" }, shown);
    const foot = h("div", { class: "src-foot" });
    if (s.finished && source.cited) foot.append(h("span", { class: "tag cited" }, "Cited"));
    if (typeof source.rerank_score === "number") {
      foot.append(
        h(
          "span",
          { class: "src-score", title: "How relevant the reranker judged this passage to the question" },
          meter(source.rerank_score, null, true),
          `Relevance ${two(source.rerank_score)}`
        )
      );
    }
    if (many && source.subquery !== null && source.subquery !== undefined) {
      foot.append(h("span", { class: "tag part" }, `Search ${source.subquery + 1}`));
    }
    if (source.trust === "community") {
      foot.append(h("span", { class: "tag community" }, "Community page, not verified"));
    }
    if (shown.length > 360) {
      const more = h("button", { type: "button", class: "more", "aria-expanded": "false" }, "Show the whole passage");
      more.addEventListener("click", () => {
        const open = item.classList.toggle("open");
        more.setAttribute("aria-expanded", String(open));
        more.textContent = open ? "Show less" : "Show the whole passage";
      });
      foot.append(more);
    }
    item.append(h("span", { class: "src-rank", "aria-hidden": "true" }, String(rank)), h("div", null, where, text, foot));
    item.addEventListener("mouseenter", () => light(s, { source: rank }));
    item.addEventListener("mouseleave", () => clearLit());
    return item;
  }

  function showSource(rank) {
    const item = byId(`src-${rank}`);
    if (!item) return;
    item.scrollIntoView({ block: "nearest", behavior: motion() ? "smooth" : "auto" });
    item.focus({ preventScroll: true });
    item.classList.add("flash");
    setTimeout(() => item.classList.remove("flash"), 1400);
  }

  // ---- highlighting and threads ----------------------------------------------------------

  let litPairs = []; // the threads on show for the pointed-at sentence or passage

  function clearLit() {
    for (const node of document.querySelectorAll(".lit")) node.classList.remove("lit");
    litPairs = [];
    ui.threads.replaceChildren();
    ui.threads.classList.remove("reveal");
  }

  // On wide screens the answer stays in view while the passages scroll past it, if it fits.
  function pinAnswer() {
    const column = ui.answer.parentElement;
    const wide = getComputedStyle(ui.threads).display !== "none";
    ui.result.classList.toggle("pinned", wide && column.offsetHeight < window.innerHeight - 120);
  }

  function light(s, { sentence, source }) {
    if (s !== state) return;
    clearLit();
    const pairs = [];
    if (sentence !== undefined) {
      const entry = s.sentences[sentence];
      if (!entry) return;
      entry.el.classList.add("lit");
      for (const button of entry.el.querySelectorAll(".cite")) button.classList.add("lit");
      for (const key of entry.keys) {
        const item = byId(`src-${s.byKey.get(key)}`);
        if (item) {
          item.classList.add("lit");
          pairs.push([entry.el, item, key]);
        }
      }
    } else {
      const item = byId(`src-${source}`);
      if (!item) return;
      item.classList.add("lit");
      const key = item.getAttribute("data-key");
      for (const entry of s.sentences) {
        if (!entry.keys.includes(key)) continue;
        entry.el.classList.add("lit");
        for (const button of entry.el.querySelectorAll(".cite")) {
          if (button.getAttribute("data-key") === key) button.classList.add("lit");
        }
        pairs.push([entry.el, item, key]);
      }
    }
    litPairs = pairs;
    drawThreads(pairs, false);
  }

  function drawThreads(pairs, reveal, still) {
    const svg = ui.threads;
    svg.replaceChildren();
    svg.classList.toggle("reveal", reveal);
    if (!pairs.length || getComputedStyle(svg).display === "none") return;
    const box = svg.getBoundingClientRect();
    const column = ui.answer.parentElement.getBoundingClientRect();
    const x1 = column.right - box.left + 10;
    pairs.forEach(([sentenceEl, item, key], i) => {
      const button = [...sentenceEl.querySelectorAll(".cite")].find((b) => b.getAttribute("data-key") === key);
      const from = (button || sentenceEl).getBoundingClientRect();
      const rank = item.querySelector(".src-rank").getBoundingClientRect();
      const y1 = from.top + from.height / 2 - box.top;
      const x2 = rank.left - box.left - 7;
      const y2 = rank.top + rank.height / 2 - box.top;
      const bend = Math.max(22, (x2 - x1) * 0.55);
      const path = document.createElementNS(SVG, "path");
      path.setAttribute("d", `M${x1},${y1} C${x1 + bend},${y1} ${x2 - bend},${y2} ${x2},${y2}`);
      const start = document.createElementNS(SVG, "circle");
      start.setAttribute("cx", String(x1));
      start.setAttribute("cy", String(y1));
      start.setAttribute("r", "3");
      const end = document.createElementNS(SVG, "circle");
      end.setAttribute("cx", String(x2));
      end.setAttribute("cy", String(y2));
      end.setAttribute("r", "2.5");
      svg.append(path, start, end);
      if (motion() && !still) {
        const length = path.getTotalLength();
        path.style.setProperty("--len", String(length));
        path.style.animationDelay = `${reveal ? i * 70 : 0}ms`;
        path.classList.add("draw");
      }
    });
  }

  // When an answer is complete, every sentence's thread is drawn once, then fades: the one
  // moment the page moves on its own, showing that each sentence is tied to a source.
  let revealTimer = null;
  function revealThreads(s) {
    clearTimeout(revealTimer);
    if (!motion() || !s.sentences.length) return;
    const pairs = [];
    for (const entry of s.sentences) {
      for (const key of entry.keys) {
        const item = byId(`src-${s.byKey.get(key)}`);
        if (item) pairs.push([entry.el, item, key]);
      }
    }
    if (!pairs.length) return;
    requestAnimationFrame(() => {
      if (s !== state) return;
      drawThreads(pairs.slice(0, 24), true);
      revealTimer = setTimeout(() => {
        if (ui.threads.classList.contains("reveal")) clearLit();
      }, 2700);
    });
  }

  window.addEventListener("resize", () => {
    clearLit();
    if (state && state.finished) pinAnswer();
  });

  // A pinned answer moves against the passages as the page scrolls: redraw the threads.
  let scrollFrame = 0;
  window.addEventListener(
    "scroll",
    () => {
      if (!ui.result.classList.contains("pinned") || scrollFrame) return;
      scrollFrame = requestAnimationFrame(() => {
        scrollFrame = 0;
        if (ui.threads.classList.contains("reveal")) clearLit();
        else if (litPairs.length) drawThreads(litPairs, false, true);
      });
    },
    { passive: true }
  );

  // ---- start ---------------------------------------------------------------------------

  function showExamples() {
    const questions = (config.example_questions || []).filter(Boolean);
    if (!questions.length) return;
    ui.exampleList.replaceChildren(
      ...questions.map((question) => {
        const button = h("button", { type: "button", class: "example" }, question);
        button.addEventListener("click", () => {
          ui.question.value = question;
          ask(question);
        });
        return h("li", null, button);
      })
    );
    ui.examples.hidden = false;
  }

  ui.community.checked = Boolean(config.include_community_default);
  ui.footVersion.textContent = config.version ? `${config.title} ${config.version}` : config.title;
  function linkedQuestion() {
    const match = /^#q=(.+)$/.exec(location.hash);
    if (!match) return "";
    try {
      return decodeURIComponent(match[1]).trim().slice(0, 4000);
    } catch (e) {
      return "";
    }
  }

  labelThemeToggle();
  updateKeyButton();
  showExamples();
  refreshStatus();
  const linked = linkedQuestion();
  if (linked) {
    ui.question.value = linked;
    ask(linked);
  } else {
    ui.question.focus({ preventScroll: true });
  }
})();
