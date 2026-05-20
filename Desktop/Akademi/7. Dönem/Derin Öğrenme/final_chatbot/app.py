import html
import time
import requests
import streamlit as st

OLLAMA_BASE = "http://localhost:11434"
OLLAMA_CHAT = f"{OLLAMA_BASE}/api/chat"
OLLAMA_TAGS = f"{OLLAMA_BASE}/api/tags"

DEFAULT_MODELS = ["llama3.2:3b", "qwen2.5:0.5b"]

# ---------------------------
# UI (CSS) — modern chat görünümü
# ---------------------------
CSS = """
<style>
/* Sayfa genel */
.block-container { padding-top: 1.2rem; max-width: 1100px; }
h1, h2, h3 { letter-spacing: -0.2px; }

/* Üst bilgi kartı */
.topbar {
  display:flex; align-items:center; justify-content:space-between;
  gap:12px; padding:14px 16px; border:1px solid rgba(0,0,0,.08);
  border-radius:16px; background: rgba(255,255,255,.70);
  backdrop-filter: blur(6px);
}
.badge {
  display:inline-flex; align-items:center; gap:8px;
  padding:6px 10px; border-radius:999px;
  border:1px solid rgba(0,0,0,.08);
  background: rgba(0,0,0,.03);
  font-size: 12px;
}
.dot { width:10px; height:10px; border-radius:50%; display:inline-block; }
.dot-ok { background:#16a34a; }
.dot-bad { background:#dc2626; }

/* Chat alanı */
.chatbox {
  margin-top: 14px;
  border: 1px solid rgba(0,0,0,.08);
  border-radius: 18px;
  background: rgba(255,255,255,.72);
  backdrop-filter: blur(6px);
  padding: 14px;
  height: 560px;
  overflow-y: auto;
}

/* Mesaj satırları */
.row { display:flex; gap:10px; margin: 12px 0; align-items:flex-end; }
.row.user { justify-content:flex-end; }
.row.bot { justify-content:flex-start; }

/* Avatar */
.avatar {
  width: 34px; height: 34px; border-radius: 999px;
  display:flex; align-items:center; justify-content:center;
  border:1px solid rgba(0,0,0,.10);
  background: rgba(0,0,0,.04);
  flex: 0 0 auto;
  font-size: 18px;
}

/* Balon */
.bubble {
  max-width: 74%;
  padding: 12px 14px;
  border-radius: 18px;
  border: 1px solid rgba(0,0,0,.08);
  line-height: 1.35;
  box-shadow: 0 8px 20px rgba(0,0,0,.04);
  white-space: pre-wrap;
  word-wrap: break-word;
}
.bubble.user {
  background: #0ea5e9;
  color: white;
  border-top-right-radius: 8px;
}
.bubble.bot {
  background: rgba(255,255,255,.92);
  color: #0f172a;
  border-top-left-radius: 8px;
}

/* Alt giriş alanı */
.inputbar {
  margin-top: 12px;
  border: 1px solid rgba(0,0,0,.08);
  border-radius: 18px;
  background: rgba(255,255,255,.72);
  padding: 12px;
}
.smallhint { color: rgba(15,23,42,.65); font-size: 12px; margin-top: 6px; }
</style>
"""

# ---------------------------
# Helpers
# ---------------------------
def ollama_online() -> bool:
    try:
        r = requests.get(OLLAMA_TAGS, timeout=2)
        return r.ok
    except Exception:
        return False

def get_models():
    # Ollama'dan model listesini çek (varsa). Yoksa default liste.
    try:
        r = requests.get(OLLAMA_TAGS, timeout=3)
        r.raise_for_status()
        data = r.json()
        models = [m.get("name") for m in data.get("models", []) if m.get("name")]
        # Beklenen iki model yoksa bile listede olanları göster.
        if models:
            return models
    except Exception:
        pass
    return DEFAULT_MODELS

def safe_text(s: str) -> str:
    # HTML escape + newline koru
    return html.escape(s).replace("\n", "<br>")

def render_message(role: str, content: str):
    # role: "user" | "assistant"
    if role == "user":
        st.markdown(
            f"""
            <div class="row user">
              <div class="bubble user">{safe_text(content)}</div>
              <div class="avatar">🙂</div>
            </div>
            """,
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f"""
            <div class="row bot">
              <div class="avatar">🤖</div>
              <div class="bubble bot">{safe_text(content)}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

def call_ollama(model: str, messages: list[dict], temperature: float, max_tokens: int) -> str:
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": float(temperature),
            "num_predict": int(max_tokens),
        },
    }
    r = requests.post(OLLAMA_CHAT, json=payload, timeout=120)
    r.raise_for_status()
    data = r.json()
    return (data.get("message") or {}).get("content", "").strip()

# ---------------------------
# Streamlit Page
# ---------------------------
st.set_page_config(page_title="2 LLM Chatbot (Streamlit + Ollama)", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)

online = ollama_online()
models = get_models()

# Sidebar
with st.sidebar:
    st.subheader("Ayarlar")
    model = st.selectbox("Model seç", models, index=0 if models else 0)

    temperature = st.slider("Temperature", 0.0, 1.0, 0.4, 0.05)
    max_tokens = st.slider("Max tokens", 64, 1024, 512, 32)

    st.divider()
    st.markdown("**Samed Alp Arslan — 220205012**")
    st.caption("Bu projede iki farklı LLM aynı arayüzde seçilerek ayrı ayrı çalıştırılır ve yanıtlar karşılaştırılabilir.")
    st.caption("Modeller: `llama3.2:3b` ve `qwen2.5:0.5b`")


    if st.button("Bu modelin sohbetini temizle", use_container_width=True):
        st.session_state.histories[model] = []
        st.rerun()

    if st.button("Tüm sohbetleri temizle", use_container_width=True):
        st.session_state.histories = {m: [] for m in models}
        st.rerun()

# Session state init
if "histories" not in st.session_state:
    st.session_state.histories = {m: [] for m in models}

# Eğer model listesi değiştiyse eksik anahtarları ekle
for m in models:
    st.session_state.histories.setdefault(m, [])

history = st.session_state.histories[model]

# Topbar
status_dot = "dot-ok" if online else "dot-bad"
status_text = "Ollama Online" if online else "Ollama Offline"
st.markdown(
    f"""
    <div class="topbar">
      <div>
        <div style="font-size:20px; font-weight:700;">Akıllı Eğitim Asistanı — 2 Model Chatbot</div>
        <div style="color: rgba(15,23,42,.65); font-size: 13px;">
          Seçili model: <b>{html.escape(model)}</b>
        </div>
      </div>
      <div class="badge">
        <span class="dot {status_dot}"></span>
        <span>{status_text}</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True
)

# Chatbox
st.markdown('<div class="chatbox">', unsafe_allow_html=True)

if not history:
    render_message("assistant", "Merhaba! Model seç ve mesajını yaz. Ben cevaplayayım.")

for msg in history:
    render_message(msg["role"], msg["content"])

st.markdown("</div>", unsafe_allow_html=True)

# Input area (Gönder butonlu)
st.markdown('<div class="inputbar">', unsafe_allow_html=True)

with st.form("chat_form", clear_on_submit=True):
    user_text = st.text_input("Message", placeholder="Mesajını yaz…")
    col1, col2 = st.columns([1, 6])
    with col1:
        submitted = st.form_submit_button("Gönder")
    with col2:
        st.markdown('<div class="smallhint">Enter ile de gönderebilirsin. Model değiştirince sohbet geçmişi ayrı tutulur.</div>', unsafe_allow_html=True)

st.markdown("</div>", unsafe_allow_html=True)

if submitted and user_text.strip():
    if not online:
        st.error("Ollama kapalı görünüyor. Ollama çalıştığından emin ol (localhost:11434).")
        st.stop()

    # Kullanıcı mesajını kaydet
    history.append({"role": "user", "content": user_text.strip()})

    # Sistem mesajı + geçmişi modele gönder
    system = {
        "role": "system",
        "content": "Türkçe konuş. Öğretici ol. Adım adım anlat. Gereksiz uzatma.",
    }
    messages_for_model = [system] + history

    # Yanıt üret
    with st.spinner("Yanıt üretiliyor..."):
        try:
            answer = call_ollama(
                model=model,
                messages=messages_for_model,
                temperature=temperature,
                max_tokens=max_tokens
            )
        except requests.exceptions.ConnectionError:
            answer = "Ollama'ya bağlanamadım. Ollama çalışıyor mu?"
        except requests.HTTPError as e:
            answer = f"Ollama HTTP hatası: {e}"
        except Exception as e:
            answer = f"Hata: {e}"

    history.append({"role": "assistant", "content": answer})

    # UI yenilensin (mesajlar chatbox'a düşsün)
    st.rerun()
