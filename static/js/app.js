"use strict";

(() => {
  const form = document.getElementById("question-form");
  const input = document.getElementById("question");
  const submit = document.getElementById("submit-question");
  const submitLabel = document.getElementById("submit-label");
  const clear = document.getElementById("clear-chat");
  const messages = document.getElementById("messages");
  const empty = document.getElementById("empty-state");
  const formError = document.getElementById("form-error");
  const status = document.getElementById("backend-status");
  const statusLabel = document.getElementById("status-label");
  const suggestions = [...document.querySelectorAll(".suggestion")];
  let busy = false;
  let turnNumber = 0;

  function node(tag, className, text) {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text !== undefined) element.textContent = text;
    return element;
  }

  function icon(name, className = "") {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("class", `icon ${className}`);
    svg.setAttribute("aria-hidden", "true");
    const use = document.createElementNS(svg.namespaceURI, "use");
    use.setAttribute("href", `#${name}`);
    svg.append(use);
    return svg;
  }

  function assistantMark() {
    const mark = node("span", "assistant-mark");
    mark.append(icon("spark"));
    return mark;
  }

  function updateControls() {
    submit.disabled = busy || !input.value.trim();
    submit.classList.toggle("is-loading", busy);
    submitLabel.textContent = busy ? "Working…" : "Ask assistant";
    form.setAttribute("aria-busy", String(busy));
    input.readOnly = busy;
    clear.disabled = busy || !messages.children.length;
    suggestions.forEach(button => { button.disabled = busy; });
  }

  function scrollLatest() { messages.scrollTop = messages.scrollHeight; }

  function sourceDetails(sources, turn) {
    const details = node("details", "sources");
    const summary = node("summary");
    summary.append(icon("file"), node("span", "", `Supporting sources · ${sources.length}`), icon("chevron", "chevron"));
    const list = node("div", "source-list");
    const targets = new Map();
    for (const source of sources) {
      const card = node("article", "source-card");
      card.tabIndex = -1;
      if (Number.isInteger(source.evidence_id) && source.evidence_id > 0) {
        card.id = `source-${turn}-${source.evidence_id}`;
        card.append(node("span", "evidence-tag", `Evidence ${source.evidence_id}`));
        targets.set(source.evidence_id, card);
      }
      const heading = node("div", "source-heading");
      const name = (typeof source.file_name === "string" && source.file_name) ||
        (typeof source.document_id === "string" && source.document_id) || "Source reference";
      heading.append(icon("file"), node("span", "source-name", name));
      card.append(heading);
      if (typeof source.section_path === "string" && source.section_path) {
        card.append(node("p", "source-detail", `Section: ${source.section_path}`));
      }
      const locations = [];
      for (const [key, label] of [["page", "Page"], ["slide", "Slide"], ["row_number", "Row"]]) {
        if (Number.isInteger(source[key]) && source[key] > 0) locations.push(`${label} ${source[key]}`);
      }
      if (Array.isArray(source.row_numbers) && source.row_numbers.every(Number.isInteger) && source.row_numbers.length) {
        locations.push(`Rows ${source.row_numbers.join(", ")}`);
      }
      if (typeof source.control_id === "string" && source.control_id) locations.push(source.control_id);
      if (locations.length) card.append(node("p", "source-detail", locations.join(" · ")));
      if (typeof source.approval_status === "string" && source.approval_status) {
        card.append(node("p", "source-detail", `Approval: ${source.approval_status.replaceAll("_", " ")}`));
      }
      if (typeof source.content_qualification === "string" && source.content_qualification) {
        card.append(node("p", "source-detail source-qualification", source.content_qualification));
      }
      list.append(card);
    }
    details.append(summary, list);
    return { details, targets };
  }

  function renderAnswer(reply, data, turn) {
    const header = node("div", "reply-header");
    const badge = node("span", "cache-badge");
    if (data.cache_hit === true) {
      badge.classList.add("cache-hit"); badge.textContent = "Cache Hit";
    } else if (data.cache_hit === false) {
      badge.classList.add("cache-miss"); badge.textContent = "Cache Miss";
    } else {
      badge.classList.add("cache-unknown"); badge.textContent = "Cache status unavailable";
    }
    header.append(assistantMark(), node("span", "reply-name", "Knowledge Assistant"), badge);
    const body = node("div", "answer-text");
    const references = data.sources.length ? sourceDetails(data.sources, turn) : null;
    const pattern = /\[Evidence\s+(\d+)\]/gi;
    let end = 0;
    for (const match of data.answer.matchAll(pattern)) {
      body.append(document.createTextNode(data.answer.slice(end, match.index)));
      const target = references?.targets.get(Number(match[1]));
      if (target) {
        const citation = node("button", "citation", match[0]);
        citation.type = "button";
        citation.setAttribute("aria-label", `View evidence ${match[1]}`);
        citation.addEventListener("click", () => {
          references.details.open = true;
          target.scrollIntoView({ block: "nearest" });
          target.focus({ preventScroll: true });
        });
        body.append(citation);
      } else body.append(document.createTextNode(match[0]));
      end = match.index + match[0].length;
    }
    body.append(document.createTextNode(data.answer.slice(end)));
    reply.replaceChildren(header, body);
    if (references) reply.append(references.details);
    else reply.append(node("p", "no-sources", "No supporting sources were returned."));
  }

  async function ask(question) {
    if (busy) return;
    question = question.trim();
    formError.hidden = true;
    if (!question || question.length > 4000) {
      formError.textContent = "Enter a question with up to 4,000 characters.";
      formError.hidden = false;
      input.focus();
      return;
    }
    busy = true;
    input.value = "";
    input.style.height = "";
    const turn = ++turnNumber;
    const article = node("article", "turn");
    const questionNode = node("div", "question-message");
    questionNode.append(node("span", "question-label", "YOU"), document.createTextNode(question));
    const reply = node("div", "assistant-reply");
    const loading = node("div", "loading-message");
    loading.setAttribute("role", "status");
    loading.append(node("span", "spinner"), document.createTextNode("Finding an answer in your company documents…"));
    reply.append(loading);
    article.append(questionNode, reply);
    messages.append(article);
    empty.hidden = true;
    updateControls();
    document.getElementById("chat-panel").scrollIntoView({ block: "nearest" });
    scrollLatest();
    try {
      const response = await fetch("/ask", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question })
      });
      let data;
      try { data = await response.json(); }
      catch { throw new Error("The service returned an unreadable response. Please try again."); }
      if (!response.ok) {
        const message = response.status === 422 ? "Enter a question with up to 4,000 characters." :
          typeof data.detail === "string" && data.detail.length <= 300 ? data.detail : "Unable to get an answer right now. Please try again.";
        throw new Error(message);
      }
      if (!data || typeof data.answer !== "string" || !data.answer.trim() || !Array.isArray(data.sources) ||
          !data.sources.every(source => source && typeof source === "object" && !Array.isArray(source)) ||
          (data.cache_hit != null && typeof data.cache_hit !== "boolean")) {
        throw new Error("The service returned an unexpected response. Please try again.");
      }
      renderAnswer(reply, data, turn);
    } catch (error) {
      const message = error instanceof TypeError ? "Unable to connect to the assistant. Check that the local service is running and try again." : error.message;
      const alert = node("div", "error-message", message || "Unable to get an answer. Please try again.");
      alert.setAttribute("role", "alert");
      reply.replaceChildren(alert);
    } finally {
      busy = false;
      updateControls();
      scrollLatest();
      input.focus({ preventScroll: true });
      refreshHealth();
    }
  }

  async function refreshHealth() {
    if (document.hidden) return;
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 3000);
    try {
      const response = await fetch("/health", { cache: "no-store", signal: controller.signal });
      const data = await response.json();
      const ready = response.ok && data.status === "ready";
      status.className = `backend-status ${ready ? data.busy ? "is-working" : "is-ready" : "is-offline"}`;
      statusLabel.textContent = ready ? data.busy ? "Working" : "Available" : "Unavailable";
    } catch {
      status.className = "backend-status is-offline";
      statusLabel.textContent = "Unavailable";
    } finally { clearTimeout(timeout); }
  }

  form.addEventListener("submit", event => { event.preventDefault(); ask(input.value); });
  input.addEventListener("input", () => {
    input.style.height = "auto";
    input.style.height = `${Math.min(input.scrollHeight, 140)}px`;
    formError.hidden = true;
    updateControls();
  });
  input.addEventListener("keydown", event => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      ask(input.value);
    }
  });
  suggestions.forEach(button => button.addEventListener("click", () => ask(button.dataset.question)));
  clear.addEventListener("click", () => {
    if (busy) return;
    messages.replaceChildren();
    empty.hidden = false;
    formError.hidden = true;
    input.value = "";
    input.style.height = "";
    updateControls();
    input.focus({ preventScroll: true });
  });
  document.addEventListener("visibilitychange", refreshHealth);
  refreshHealth();
  setInterval(refreshHealth, 15000);
})();
