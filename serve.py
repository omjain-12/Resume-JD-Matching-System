import os

from src.api.server import create_app
from src.config.config import AppConfig


def main() -> None:
    config = AppConfig.default()
    port = int(os.environ.get("PORT", 5000))
    app = create_app(config)
    app.run(host="0.0.0.0", port=port, debug=False)


if __name__ == "__main__":
    main()
