const log = document.getElementById("log");
const form = document.getElementById("form");
const input = document.getElementById("input");
const roleSelect = document.getElementById("role");
const docsList = document.getElementById("docs");

const newSessionId = () => crypto.randomUUID().replace(/-/g, "");
let sessionId = newSessionId();

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  Object.assign(node, attrs);
  for (const child of children) node.append(child);
  return node;
}

function addMessage(kind, ...children) {
  const node = el("div", { className: `msg ${kind}` }, ...children);
  log.append(node);
  node.scrollIntoView({ behavior: "smooth", block: "end" });
  return node;
}

function renderAnswer(data) {
  const body = el("div");
  for (const part of data.parts) {
    body.append(part.text);
    for (const n of part.sources) body.append(el("sup", { textContent: `[${n}]` }));
  }
  if (data.sources.length) {
    const list = el("div", { className: "sources" });
    for (const s of data.sources) {
      const where = s.section ? `${s.title} › ${s.section}` : s.title;
      const card = el("div", { className: "source" }, el("b", { textContent: `[${s.number}] ${where}` }));
      for (const quote of s.quotes.slice(0, 2)) card.append(el("q", { textContent: quote }));
      list.append(card);
    }
    body.append(list);
  }
  if (data.searches.length) {
    body.append(el("div", { className: "searched", textContent: `Searched: ${data.searches.map((q) => `"${q}"`).join(", ")}` }));
  }
  return body;
}

// Without a Claude API key the page still shows what retrieval found for this role.
async function renderSearchOnly(question) {
  const params = new URLSearchParams({ q: question.slice(0, 300), role: roleSelect.value, k: "3" });
  const res = await fetch(`/api/search?${params}`);
  const hits = res.ok ? await res.json() : [];
  const body = el("div", {}, hits.length
    ? "The AI part isn't connected in this demo run, so here are the handbook passages the search found:"
    : "The AI part isn't connected in this demo run, and the search found nothing relevant in the documents you can read.");
  const list = el("div", { className: "sources" });
  hits.forEach((h, i) => {
    const where = h.section ? `${h.title} › ${h.section}` : h.title;
    list.append(el("div", { className: "source" }, el("b", { textContent: `[${i + 1}] ${where}` }), el("q", { textContent: h.text })));
  });
  body.append(list);
  return body;
}

async function loadDocs() {
  const res = await fetch(`/api/documents?role=${encodeURIComponent(roleSelect.value)}`);
  const docs = await res.json();
  docsList.replaceChildren(
    ...docs.map((d) => el("li", {}, d.title, el("span", { textContent: d.kind === "pdf" ? " (PDF)" : "" })))
  );
}

async function ask(question) {
  addMessage("user", question);
  const button = form.querySelector("button");
  button.disabled = true;
  const pending = addMessage("bot", "Looking it up...");
  try {
    const res = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sessionId, role: roleSelect.value, message: question }),
    });
    const data = await res.json();
    if (res.status === 502) {
      pending.replaceChildren(await renderSearchOnly(question));
      return;
    }
    if (!res.ok) throw new Error(data.detail || "Something went wrong.");
    pending.replaceChildren(renderAnswer(data));
  } catch (err) {
    pending.classList.add("error");
    pending.textContent = err.message;
  } finally {
    button.disabled = false;
    input.focus();
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const question = input.value.trim();
  if (!question) return;
  input.value = "";
  ask(question);
});

document.getElementById("examples").addEventListener("click", (event) => {
  if (event.target.tagName === "BUTTON") ask(event.target.textContent);
});

roleSelect.addEventListener("change", () => {
  sessionId = newSessionId();
  log.replaceChildren();
  addMessage("bot", `New conversation as ${roleSelect.options[roleSelect.selectedIndex].text}.`);
  loadDocs();
});

loadDocs();
