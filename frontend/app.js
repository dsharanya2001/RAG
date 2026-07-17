const API_BASE = "";

const messagesEl = document.getElementById("messages");
const messagesInner = document.getElementById("messagesInner");
const chatForm = document.getElementById("chatForm");
const messageInput = document.getElementById("messageInput");
const sendBtn = document.getElementById("sendBtn");
const newChatBtn = document.getElementById("newChat");
const statusCard = document.getElementById("statusCard");
const statusDetail = document.getElementById("statusDetail");
const suggestions = document.getElementById("suggestions");
const scrollBottomBtn = document.getElementById("scrollBottomBtn");

let isLoading = false;
let welcomeRemoved = false;
let conversationHistory = [];
const MAX_HISTORY_MESSAGES = 6;

function getHistoryForApi() {
  return conversationHistory.slice(-MAX_HISTORY_MESSAGES).map((msg) => ({
    role: msg.role,
    content: msg.content.length > 500 ? msg.content.slice(0, 500) + "..." : msg.content,
  }));
}
let userScrolledUp = false;

function removeWelcome() {
  if (welcomeRemoved) return;
  const welcome = messagesInner.querySelector(".welcome");
  if (welcome) welcome.remove();
  welcomeRemoved = true;
}

function isNearBottom() {
  const threshold = 80;
  return messagesEl.scrollHeight - messagesEl.scrollTop - messagesEl.clientHeight < threshold;
}

function updateScrollButton() {
  userScrolledUp = !isNearBottom();
  scrollBottomBtn.classList.toggle("visible", userScrolledUp);
}

function scrollToBottom(force = false) {
  if (!force && userScrolledUp) return;

  requestAnimationFrame(() => {
    messagesEl.scrollTop = messagesEl.scrollHeight;
    userScrolledUp = false;
    scrollBottomBtn.classList.remove("visible");
  });
}

function autoResizeTextarea() {
  messageInput.style.height = "auto";
  messageInput.style.height = Math.min(messageInput.scrollHeight, 120) + "px";
}

function setInputEnabled(enabled) {
  messageInput.disabled = !enabled;
  sendBtn.disabled = !enabled;
  if (enabled) {
    messageInput.focus();
  }
}

function createMessageElement(role, content) {
  const div = document.createElement("div");
  div.className = `message ${role}`;

  const avatar = document.createElement("div");
  avatar.className = "message-avatar";
  avatar.textContent = role === "user" ? "You" : "AI";

  const contentEl = document.createElement("div");
  contentEl.className = "message-content";

  if (typeof content === "string") {
    contentEl.textContent = content;
  } else {
    contentEl.appendChild(content);
  }

  div.appendChild(avatar);
  div.appendChild(contentEl);
  return div;
}

function createTypingIndicator() {
  const div = document.createElement("div");
  div.className = "message assistant";
  div.id = "typingIndicator";

  const avatar = document.createElement("div");
  avatar.className = "message-avatar";
  avatar.textContent = "AI";

  const content = document.createElement("div");
  content.className = "message-content";
  content.innerHTML =
    '<div class="typing-indicator"><span></span><span></span><span></span></div>';

  div.appendChild(avatar);
  div.appendChild(content);
  return div;
}

async function checkHealth() {
  try {
    const res = await fetch(`${API_BASE}/api/health`);
    const data = await res.json();
    const label = statusCard.querySelector(".status-label");

    if (data.groq_configured && data.vector_store_count > 0) {
      statusCard.className = "status-card ready";
      label.textContent = "Ready";
      statusDetail.textContent = `${data.vector_store_count} documents indexed`;
    } else if (!data.groq_configured) {
      statusCard.className = "status-card warning";
      label.textContent = "API key missing";
      statusDetail.textContent = "Set GROQ_API_KEY in .env";
    } else {
      statusCard.className = "status-card warning";
      label.textContent = "No documents";
      statusDetail.textContent = "Run: python scripts/ingest.py";
    }
  } catch {
    statusCard.className = "status-card warning";
    statusCard.querySelector(".status-label").textContent = "Offline";
    statusDetail.textContent = "Start the server with python run.py";
  }
}

async function sendMessage(text) {
  const query = text.trim();
  if (!query || isLoading) return;

  removeWelcome();
  isLoading = true;
  setInputEnabled(false);

  messagesInner.appendChild(createMessageElement("user", query));
  scrollToBottom(true);

  const typing = createTypingIndicator();
  messagesInner.appendChild(typing);
  scrollToBottom(true);

  let answer = "";

  try {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 120000);

    const res = await fetch(`${API_BASE}/api/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message: query,
        top_k: 8,
        history: getHistoryForApi(),
      }),
      signal: controller.signal,
    });

    clearTimeout(timeout);
    document.getElementById("typingIndicator")?.remove();

    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      answer = err.detail || "Something went wrong. Please try again.";
    } else {
      const data = await res.json();
      answer = data.answer;
    }
  } catch (err) {
    document.getElementById("typingIndicator")?.remove();
    if (err.name === "AbortError") {
      answer = "Request timed out. Please try again.";
    } else {
      answer = "Could not reach the server. Make sure it is running.";
    }
  } finally {
    isLoading = false;
    setInputEnabled(true);
  }

  messagesInner.appendChild(createMessageElement("assistant", answer));
  conversationHistory.push({ role: "user", content: query });
  conversationHistory.push({ role: "assistant", content: answer });

  scrollToBottom(true);
}

chatForm.addEventListener("submit", (e) => {
  e.preventDefault();
  const text = messageInput.value;
  messageInput.value = "";
  autoResizeTextarea();
  sendMessage(text);
});

messageInput.addEventListener("input", autoResizeTextarea);

messageInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    chatForm.requestSubmit();
  }
});

messagesEl.addEventListener("scroll", updateScrollButton, { passive: true });

scrollBottomBtn.addEventListener("click", () => scrollToBottom(true));

function getWelcomeHtml() {
  return `
    <div class="welcome">
      <div class="welcome-icon">
        <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
          <circle cx="12" cy="12" r="10"/>
          <path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3"/>
          <line x1="12" y1="17" x2="12.01" y2="17"/>
        </svg>
      </div>
      <h3>How can I help you today?</h3>
      <p>Ask anything about your ingested PDF documents.</p>
    </div>`;
}

function startNewChat() {
  if (isLoading) return;

  conversationHistory = [];
  userScrolledUp = false;
  messagesInner.innerHTML = getWelcomeHtml();
  welcomeRemoved = false;
  scrollBottomBtn.classList.remove("visible");
  messagesEl.scrollTop = 0;
  messageInput.value = "";
  autoResizeTextarea();
  messageInput.focus();
}

newChatBtn.addEventListener("click", startNewChat);

suggestions.addEventListener("click", (e) => {
  const btn = e.target.closest(".suggestion");
  if (!btn) return;
  sendMessage(btn.dataset.query);
});

checkHealth();
messageInput.focus();
