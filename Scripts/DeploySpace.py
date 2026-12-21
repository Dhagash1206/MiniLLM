"""Create/update the static chat Space (Transformers.js in the browser) and point it at the model repo.

Static Spaces are free for every account. The model repo must be public and contain the
`onnx/` folder written by `python -m MiniLLM.ONNXExport`, because visitors' browsers download it.
The page is built by ChatSpace/ChatClient.js. A static Space still needs a document as its entry file,
so this script writes the one-line `index.html` that loads the script; the repo holds no HTML or CSS.

Usage:
    python Scripts/DeploySpace.py --space $HF_USERNAME/minillm-chat --model-repo $HF_USERNAME/minillm-125m-chat
    python Scripts/DeploySpace.py --preview    # local copy at http://127.0.0.1:8000/?model=<public model repo>
"""

import argparse
import http.server
from pathlib import Path

from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi

SPACE_DIR = Path(__file__).resolve().parent.parent / "ChatSpace"
ENTRY_FILE = "index.html"  # app_file in ChatSpace/README.md
ENTRY_DOCUMENT = '<!doctype html><meta charset="utf-8"><script type="module" src="ChatClient.js"></script>\n'
OBSOLETE_FILES = ("ChatPage.html", "ChatStyles.css")  # uploaded by earlier versions of this script


def preview(port: int) -> None:
    class PreviewHandler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(SPACE_DIR), **kwargs)

        def do_GET(self):
            if self.path.split("?")[0] not in ("/", f"/{ENTRY_FILE}"):
                return super().do_GET()
            body = ENTRY_DOCUMENT.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return None

    with http.server.ThreadingHTTPServer(("127.0.0.1", port), PreviewHandler) as server:
        print(f"Chat page: http://127.0.0.1:{port}/?model=<public model repo>  (Ctrl+C stops)")
        server.serve_forever()


def deploy(space: str, model_repo: str, private: bool) -> None:
    api = HfApi()
    model_files = api.list_repo_files(model_repo)
    if "onnx/model_quantized.onnx" not in model_files:
        raise SystemExit(f"{model_repo} has no onnx/model_quantized.onnx; run MiniLLM.ONNXExport first")
    if api.model_info(model_repo).private:
        raise SystemExit(f"{model_repo} is private; browsers cannot download it. Make it public first.")

    api.create_repo(space, repo_type="space", space_sdk="static", private=private, exist_ok=True)
    api.add_space_variable(space, "MODEL_REPO", model_repo)
    files = [path for path in sorted(SPACE_DIR.iterdir()) if path.is_file() and not path.name.startswith(".")]
    operations = [CommitOperationAdd(path_in_repo=path.name, path_or_fileobj=str(path)) for path in files]
    operations.append(CommitOperationAdd(path_in_repo=ENTRY_FILE, path_or_fileobj=ENTRY_DOCUMENT.encode()))
    existing = set(api.list_repo_files(space, repo_type="space"))
    operations += [CommitOperationDelete(path_in_repo=name) for name in OBSOLETE_FILES if name in existing]
    # One commit, so the Space never rebuilds with a half-updated page.
    api.create_commit(repo_id=space, repo_type="space", operations=operations, commit_message="Deploy chat page")
    print(f"Deployed: https://huggingface.co/spaces/{space}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--space", help="Space repo id, e.g. user/minillm-chat")
    parser.add_argument("--model-repo", help="Public model repo with onnx/ files the page loads")
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--preview", action="store_true", help="Serve the page locally instead of deploying")
    parser.add_argument("--port", type=int, default=8000, help="Port for --preview")
    args = parser.parse_args()
    if args.preview:
        preview(args.port)
    elif args.space and args.model_repo:
        deploy(args.space, args.model_repo, args.private)
    else:
        parser.error("--space and --model-repo are required to deploy (or pass --preview)")


if __name__ == "__main__":
    main()
