import os
import json
import requests
import gradio as gr
import tempfile

# -------------------------------
# Configuration
# -------------------------------
API_KEY = os.getenv("GROQ_API_KEY", None)
MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

if not API_KEY:
    raise RuntimeError("Please set the GROQ_API_KEY environment variable before running the app.")

# Allowed legal topics
ALLOWED_TOPICS = [
    "rent", "tenant", "landlord", "rental",
    "consumer", "refund", "complaint",
    "women", "dowry", "harassment",
    "workplace", "salary", "employee", "rights", "labour"
]

def is_question_valid(question: str) -> bool:
    """Check if question contains allowed legal topics."""
    if not question:
        return False
    q = question.lower()
    return any(keyword in q for keyword in ALLOWED_TOPICS)

# -------------------------------
# Groq API helpers
# -------------------------------
GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_TRANSCRIBE_URL = "https://api.groq.com/openai/v1/audio/transcriptions"

HEADERS = {"Authorization": f"Bearer {API_KEY}"}

def groq_transcribe_audio(file_path: str) -> str:
    """Upload audio file to Groq transcription endpoint and return text."""
    try:
        with open(file_path, "rb") as f:
            files = {"file": (os.path.basename(file_path), f, "audio/wav")}
            data = {"model": "whisper-large-v3"}
            resp = requests.post(GROQ_TRANSCRIBE_URL, headers=HEADERS, files=files, data=data, timeout=60)
        
        resp.raise_for_status()
        j = resp.json()
        return j.get("text", "") or j.get("transcription", "") or ""
    except Exception as e:
        return f"(transcription error: {str(e)})"

def groq_chat_completion(messages: list) -> str:
    """Call Groq chat completion API."""
    try:
        payload = {"model": MODEL, "messages": messages}
        resp = requests.post(
            GROQ_CHAT_URL, 
            headers={**HEADERS, "Content-Type": "application/json"}, 
            json=payload, 
            timeout=60
        )
        resp.raise_for_status()
        j = resp.json()
        choices = j.get("choices", [])
        if choices:
            return choices[0].get("message", {}).get("content", "").strip()
        return j.get("output", "") or json.dumps(j)
    except Exception as e:
        return f"(chat API error: {str(e)})"

# -------------------------------
# Core processing functions
# -------------------------------
def process_user_input(user_text: str, chat_history: list):
    """Validate question and get response from Groq API."""
    if not user_text or user_text.strip() == "":
        return chat_history + [["", "(No question provided)"]], ""

    if not is_question_valid(user_text):
        bot_reply = "⚠ I only answer Indian legal issues: rental, workplace, consumer, and women's rights."
        return chat_history + [[user_text, bot_reply]], ""

    # Build messages with system prompt and conversation history
    messages = [{
        "role": "system", 
        "content": "You are LawMate, a legal assistant for Indian law specializing in rental disputes, consumer issues, workplace rights, and women's protection laws. Answer concisely and cite relevant Indian acts/practices where applicable."
    }]
    
    # Add conversation history
    for pair in chat_history:
        if len(pair) >= 2:
            user_msg, bot_msg = pair[0], pair[1]
            if user_msg:
                messages.append({"role": "user", "content": user_msg})
            if bot_msg:
                messages.append({"role": "assistant", "content": bot_msg})
    
    messages.append({"role": "user", "content": user_text})

    bot_reply = groq_chat_completion(messages)
    return chat_history + [[user_text, bot_reply]], ""

def transcribe_and_process(audio, chat_history):
    """Transcribe audio and process as text input."""
    if audio is None:
        return chat_history, None

    try:
        # Gradio provides file path for recorded audio
        transcription = groq_transcribe_audio(audio)
        
        if transcription.startswith("(transcription error"):
            return chat_history + [["", transcription]], None
        
        # Process transcription as regular text
        new_history, _ = process_user_input(transcription, chat_history)
        return new_history, None
    except Exception as e:
        return chat_history + [["", f"(audio processing error: {str(e)})"]], None

def render_chat(history):
    """Render chat history as HTML."""
    if not history:
        return "<div style='padding:20px;text-align:center;color:#888'>No messages yet. Start a conversation!</div>"
    
    html = "<div style='display:flex;flex-direction:column;gap:12px;padding:10px'>"
    for pair in history:
        user_msg = pair[0] or ""
        bot_msg = pair[1] or ""
        
        # User message (right aligned)
        if user_msg:
            html += f"""
            <div class='chat-message user' style='align-self:flex-end;max-width:78%;background:linear-gradient(180deg,#202020,#151515);color:#fff;border:1px solid rgba(255,213,74,0.12);border-radius:12px;padding:10px 14px;box-shadow:0 6px 18px rgba(0,0,0,0.6)'>
                <strong>👤 You</strong>
                <div style='margin-top:6px'>{user_msg}</div>
            </div>
            """
        
        # Bot message (left aligned)
        if bot_msg:
            html += f"""
            <div class='chat-message bot' style='align-self:flex-start;max-width:78%;background:linear-gradient(180deg,#262626,#1b1b1b);color:#eaeaea;border:1px solid #2b2b2b;border-radius:12px;padding:10px 14px;box-shadow:0 6px 18px rgba(0,0,0,0.6)'>
                <strong>🤖 LawMate</strong>
                <div style='margin-top:6px'>{bot_msg}</div>
            </div>
            """
    
    html += "</div>"
    return html

def clear_chat():
    """Clear chat history."""
    return [], ""

def save_last_question(history, saved_list):
    """Save the last user question."""
    if not history or len(history) == 0:
        return saved_list
    
    last_user_msg = history[-1][0]
    if last_user_msg:
        title = (last_user_msg[:60] + "...") if len(last_user_msg) > 60 else last_user_msg
        saved_list = (saved_list or []) + [title]
    
    return saved_list

# -------------------------------
# Custom CSS
# -------------------------------
css = """
:root {
    --bg: #0f0f10;
    --panel: #121212;
    --gold: #FFD54A;
    --muted: #bfbfbf;
    --bubble-user: #202020;
    --bubble-bot: #262626;
    --accent-border: rgba(255,213,74,0.12);
}

body { 
    background: linear-gradient(180deg, var(--bg), #171717); 
    color: white; 
}

.gradio-container { 
    background: transparent !important; 
}

h1 { 
    color: var(--gold) !important; 
    font-weight: 800; 
}

.gr-button-primary { 
    background: var(--gold) !important; 
    color: black !important; 
    font-weight: 700 !important; 
    border-radius: 8px !important; 
}

.gr-button-secondary {
    border-radius: 8px !important;
}

.metadata { 
    color: var(--muted); 
    font-size: 12px; 
    margin-top: 4px; 
}
"""

# -------------------------------
# Gradio Interface
# -------------------------------
with gr.Blocks() as demo:
    gr.HTML(f"<style>{css}</style>")
    gr.HTML("<h1 style='text-align:center'>⚖️ LawMate — Legal Chatbot</h1>")
    gr.Markdown("<p style='text-align:center; color:#bfbfbf'>Ask about Indian law: Rental, Consumer, Workplace, Women's Rights</p>")

    # Add "Open in new tab" button
    gr.HTML(
        "<div style='text-align:right;margin:8px 10px'>"
        "<a href='#' onclick=\"window.open(window.location.href, '_blank'); return false;\" "
        "style='background:#FFD54A;color:#000;padding:8px 12px;border-radius:8px;text-decoration:none;font-weight:700'>"
        "Open in new tab</a></div>"
    )

    with gr.Row():
        with gr.Column(scale=3):
            # Chat display
            chatbox = gr.State([])
            conversation = gr.HTML(value="<div style='padding:20px;text-align:center;color:#888'>No messages yet. Start a conversation!</div>")

            # Text input
            txt = gr.Textbox(
                placeholder="Type your legal question here...", 
                lines=2, 
                label="Your Question"
            )
            
            with gr.Row():
                send_btn = gr.Button("Send", variant="primary")
                clear_btn = gr.Button("Clear Chat", variant="secondary")

            # Audio input
            mic = gr.Audio(
                sources=["microphone"], 
                type="filepath", 
                label="Or Record Your Question"
            )

            # Event handlers
            send_btn.click(
                process_user_input, 
                inputs=[txt, chatbox], 
                outputs=[chatbox, txt]
            ).then(
                render_chat,
                inputs=[chatbox],
                outputs=[conversation]
            )

            txt.submit(
                process_user_input, 
                inputs=[txt, chatbox], 
                outputs=[chatbox, txt]
            ).then(
                render_chat,
                inputs=[chatbox],
                outputs=[conversation]
            )

            mic.stop_recording(
                transcribe_and_process,
                inputs=[mic, chatbox],
                outputs=[chatbox, mic]
            ).then(
                render_chat,
                inputs=[chatbox],
                outputs=[conversation]
            )

            clear_btn.click(
                clear_chat,
                outputs=[chatbox, txt]
            ).then(
                render_chat,
                inputs=[chatbox],
                outputs=[conversation]
            )

        with gr.Column(scale=1):
            # Sidebar
            gr.Markdown("### 📁 Saved Questions")
            saved = gr.State([])
            save_btn = gr.Button("Save Last Question", variant="secondary")
            saved_list_box = gr.Dropdown(
                choices=[], 
                label="Your Saved Questions", 
                interactive=False
            )

            save_btn.click(
                save_last_question,
                inputs=[chatbox, saved],
                outputs=[saved]
            ).then(
                lambda x: gr.Dropdown(choices=x or []),
                inputs=[saved],
                outputs=[saved_list_box]
            )

    # Footer
    gr.Markdown(
        "<div class='metadata' style='text-align:center;margin-top:20px'>"
        "⚠️ Note: This bot provides informational legal guidance only, not legal advice. "
        "Consult a qualified lawyer for legal matters."
        "</div>"
    )

# Launch
if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("PORT", 7860)),
        ssr_mode=False,
    )