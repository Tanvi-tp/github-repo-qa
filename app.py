import html

import gradio as gr

from src.rag import MODEL, ask, get_index, index_repo, parse_github_url

MAX_QUESTIONS = 30


def format_sources(sources):
    by_file = {}
    for s in sources:
        path, lines = s.rsplit(":", 1)
        by_file.setdefault(path, []).append(lines)
    rows = []
    for path, ranges in sorted(by_file.items()):
        ranges = sorted(ranges, key=lambda r: int(r.split("-")[0]))
        rows.append(f"- `{path}`, lines {', '.join(ranges)}")
    return "\n\n**Sources**\n" + "\n".join(rows)


def kb_html(idx):
    if not idx:
        return ('<div class="panel-title">Knowledge Base</div>'
                '<div class="empty">No repository indexed yet.<br>Paste a GitHub link on the left and click '
                '<b>Index repository</b>.</div>')
    rows = ""
    for p in sorted(idx["sizes"]):
        rows += (f'<tr><td class="fname">{html.escape(p)}</td><td><span class="pill">Indexed</span></td>'
                 f'<td class="num">{idx["chunk_counts"][p]}</td><td class="num">{idx["sizes"][p] / 1024:.1f} KB</td></tr>')
    note = '<div class="warn">Large repository: only the first files were indexed.</div>' if idx["truncated"] else ""
    return (f'<div class="panel-title">Knowledge Base</div>'
            f'<div class="crumbs">{html.escape(idx["name"])} &nbsp;&middot;&nbsp; {idx["files"]} files '
            f'&nbsp;&middot;&nbsp; {idx["chunks"]} chunks</div>{note}'
            f'<div class="table-wrap"><table><thead><tr><th>FILE NAME</th><th>STATUS</th>'
            f'<th class="num">CHUNKS</th><th class="num">SIZE</th></tr></thead><tbody>{rows}</tbody></table></div>')


def head_html(idx):
    sub = html.escape(idx["name"]) if idx else "No repository selected"
    state = "Ready" if idx else "Waiting for a repository"
    return (f'<div class="chat-head"><div class="chat-title">Repository Assistant</div>'
            f'<div class="chat-sub"><span class="dot"></span>{state} &nbsp;&middot;&nbsp; {sub}</div></div>')


def do_index(url, repos, progress=gr.Progress()):
    repos = list(repos or [])
    try:
        progress(0.1, desc="Checking the link")
        parse_github_url(url)
        progress(0.3, desc="Downloading and indexing (this can take a minute)")
        new_idx = index_repo(url)
    except ValueError as e:
        return (f'<div class="status err">{html.escape(str(e))}</div>',
                gr.update(), gr.update(), gr.update(), gr.update(), repos)
    except Exception:
        return ('<div class="status err">Something went wrong while indexing. Please try another repository.</div>',
                gr.update(), gr.update(), gr.update(), gr.update(), repos)
    if new_idx["name"] not in repos:
        repos.append(new_idx["name"])
    msg = f'Indexed {new_idx["files"]} files ({new_idx["chunks"]} chunks).'
    if new_idx["truncated"]:
        msg += " Large repository, so only part of it was indexed."
    return (f'<div class="status ok">{html.escape(msg)}</div>',
            gr.Dropdown(choices=repos, value=new_idx["name"]),
            kb_html(new_idx), head_html(new_idx), [], repos)


def switch_repo(name):
    idx = get_index(name.lower()) if name else None
    return kb_html(idx), head_html(idx), []


def respond(message, history, repo, k, used):
    history = list(history or [])
    if not message.strip():
        return "", history, used
    history.append({"role": "user", "content": message})
    idx = get_index(repo.lower()) if repo else None
    if used >= MAX_QUESTIONS:
        text = f"This demo allows {MAX_QUESTIONS} questions per session. Please reload the page to continue."
    elif idx is None:
        text = "Please index a repository first. Paste a GitHub link on the left and click **Index repository**."
    else:
        try:
            reply, sources = ask(message, idx, k)
            text = reply if "can't find that" in reply.lower() else reply + format_sources(sources)
            used += 1
        except Exception as e:
            text = f"Something went wrong while contacting the language model.\n\n`{type(e).__name__}`"
    history.append({"role": "assistant", "content": text})
    return "", history, used


theme = gr.themes.Base(
    primary_hue="slate", neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
    radius_size="md",
).set(
    body_background_fill="#e9ecf1",
    button_primary_background_fill="#2f3340",
    button_primary_background_fill_hover="#1f222b",
    button_primary_text_color="#ffffff",
)

CSS = """
.gradio-container { max-width: 1360px !important; }
#app { gap: 0 !important; background: #fff; border: 1px solid #dfe3ea; border-radius: 14px;
       box-shadow: 0 10px 34px rgba(25,30,50,.10); overflow: hidden; margin: 18px auto; }
#app .block, #app .form { border: none !important; box-shadow: none !important; background: transparent !important; }
#sidebar { background: #f6f7f9; border-right: 1px solid #e6e9ee; padding: 20px 16px !important; }
#kb { border-right: 1px solid #e6e9ee; padding: 20px !important; }
#chat { background: #fafbfc; padding: 0 !important; }
.brand { font-weight: 650; font-size: 17px; color: #22252e; margin-bottom: 4px; }
.tag { font-size: 12.5px; color: #7b808c; margin-bottom: 18px; }
.section-label { font-size: 11px; letter-spacing: .08em; color: #8a8f9b; margin: 16px 0 6px; }
.status { font-size: 12.5px; padding: 8px 10px; border-radius: 8px; margin-top: 8px; }
.status.ok { background: #e8f6ee; color: #1d7443; }
.status.err { background: #fdeceb; color: #a02a22; }
.panel-title { font-weight: 600; font-size: 15px; color: #22252e; }
.crumbs { font-size: 12.5px; color: #7b808c; margin: 6px 0 12px; }
.warn { font-size: 12.5px; background: #fff6e5; color: #8a5a00; padding: 7px 10px; border-radius: 8px; margin-bottom: 10px; }
.empty { color: #7b808c; font-size: 13.5px; line-height: 1.6; margin-top: 22px; }
.table-wrap { max-height: 560px; overflow-y: auto; }
table { width: 100%; border-collapse: collapse; font-size: 13px; }
th { text-align: left; font-size: 11px; letter-spacing: .06em; color: #8a8f9b; font-weight: 500; padding: 8px 6px; }
td { padding: 9px 6px; border-top: 1px solid #eef0f4; color: #3a3d47; }
.fname { font-weight: 500; color: #22252e; word-break: break-all; }
.num { text-align: right; }
.pill { background: #e8f6ee; color: #1d7443; font-size: 11px; padding: 2px 8px; border-radius: 999px; }
.chat-head { padding: 16px 20px; border-bottom: 1px solid #eceef2; background: #fff; }
.chat-title { font-weight: 600; font-size: 15px; color: #22252e; }
.chat-sub { font-size: 12px; color: #7b808c; margin-top: 2px; }
.dot { display: inline-block; width: 7px; height: 7px; background: #22a559; border-radius: 50%; margin-right: 6px; }
.disclaimer { text-align: center; font-size: 11.5px; color: #8a8f9b; padding: 8px 12px 14px; }
#chat .message.user, #chat [data-testid="user"] { background: #2f3340 !important; color: #fff !important;
    border: none !important; border-radius: 14px !important; }
#chat .message.user *, #chat [data-testid="user"] * { color: #fff !important; }
#chat .message.bot, #chat [data-testid="bot"] { background: #fff !important;
    border: 1px solid #e3e6ec !important; border-radius: 14px !important; }
#input-row { padding: 0 16px; align-items: center; }
"""

with gr.Blocks(title="Repository Assistant") as demo:
    repos_state = gr.State([])
    quota = gr.State(0)
    with gr.Row(elem_id="app", equal_height=True):
        with gr.Column(scale=2, min_width=240, elem_id="sidebar"):
            gr.HTML('<div class="brand">Repo Assistant</div>'
                    '<div class="tag">Ask questions about any public GitHub repository</div>'
                    '<div class="section-label">ADD A REPOSITORY</div>')
            url_box = gr.Textbox(placeholder="https://github.com/owner/repo", show_label=False, container=False)
            index_btn = gr.Button("Index repository", variant="primary")
            status = gr.HTML("")
            gr.HTML('<div class="section-label">ACTIVE REPOSITORY</div>')
            repo_dd = gr.Dropdown(choices=[], value=None, show_label=False, container=False)
            gr.HTML('<div class="section-label">RETRIEVAL</div>')
            k_slider = gr.Slider(1, 10, value=5, step=1, label="Chunks retrieved (top-k)")
            clear_btn = gr.Button("Clear conversation")
        with gr.Column(scale=4, min_width=330, elem_id="kb"):
            kb_panel = gr.HTML(kb_html(None))
        with gr.Column(scale=5, min_width=380, elem_id="chat"):
            head_panel = gr.HTML(head_html(None))
            chatbot = gr.Chatbot(height=440, show_label=False, placeholder="Ask a question about the codebase.")
            with gr.Row(elem_id="input-row"):
                msg = gr.Textbox(placeholder="Ask a question about the repository...", show_label=False,
                                 container=False, scale=8, lines=1)
                send = gr.Button("Send", variant="primary", scale=1, min_width=80)
            gr.Examples(examples=[["What does this project do?"], ["How do I run or install it?"],
                                  ["What are the main files and what does each one do?"],
                                  ["Where is the main entry point?"]], inputs=msg, label="Try asking")
            gr.HTML('<div class="disclaimer">AI can make mistakes. Check the cited files to verify important information.</div>')

    index_btn.click(do_index, [url_box, repos_state], [status, repo_dd, kb_panel, head_panel, chatbot, repos_state])
    url_box.submit(do_index, [url_box, repos_state], [status, repo_dd, kb_panel, head_panel, chatbot, repos_state])
    repo_dd.change(switch_repo, [repo_dd], [kb_panel, head_panel, chatbot])
    send.click(respond, [msg, chatbot, repo_dd, k_slider, quota], [msg, chatbot, quota])
    msg.submit(respond, [msg, chatbot, repo_dd, k_slider, quota], [msg, chatbot, quota])
    clear_btn.click(lambda: [], None, chatbot)

if __name__ == "__main__":
    demo.launch(theme=theme, css=CSS)