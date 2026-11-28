"""
Open a Gradio demo app: through a gradio.live link (the default), or through the course server when
Gradio's free link service is down.

    from hub_link import open_app
    open_app(demo)              # prints a https://....gradio.live link
    open_app(demo, hub=True)    # prints a https://hpc.bryant.edu/user/<you>/proxy/<port>/ link

The hub link opens only for you, while you are logged in to the course server.
"""
import os
import socket


def open_app(app, hub=False):
    if not hub:
        app.launch(share=True)
        return
    prefix = os.environ.get("JUPYTERHUB_SERVICE_PREFIX")          # e.g. /user/<your name>/
    if not prefix:
        raise RuntimeError("hub=True works only on the course's JupyterHub server. Use open_app(app) instead.")
    public = os.environ.get("JUPYTERHUB_PUBLIC_URL", "")           # https://<server>/user/<your name>/ if the hub sets it
    base = public if public.startswith("http") else "https://hpc.bryant.edu" + prefix
    with socket.socket() as s:                                     # a free port for the app
        s.bind(("", 0))
        port = s.getsockname()[1]
    url = f"{base.rstrip('/')}/proxy/{port}"                       # the full https address, so the browser's calls work
    app.launch(share=False, server_port=port, root_path=url, inline=False, quiet=True)
    print(f"Open the app here: {url}/\n(This link uses the course server instead of gradio.live, so it opens only for "
          "you while you are logged in to the server.)")
