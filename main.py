import threading
import webbrowser

import uvicorn

from server.app import create_app


def main(host="127.0.0.1", port=8000):
    app = create_app()
    threading.Timer(1.0, lambda: webbrowser.open(f"http://{host}:{port}/")).start()
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
