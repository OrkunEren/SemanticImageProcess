"""Application logging. Configure only in the main process."""
import logging
import logging.config
from contextlib import contextmanager
from pathlib import Path

import yaml


CONFIG = Path(__file__).resolve().parents[1] / "logging.yml"


@contextmanager
def logged_job(path: Path, extra_handler=None):
    with CONFIG.open(encoding="utf-8-sig") as stream:
        settings = yaml.safe_load(stream)
    path.parent.mkdir(parents=True, exist_ok=True)
    settings["handlers"]["file"]["filename"] = str(path)
    logging.config.dictConfig(settings)
    log = logging.getLogger("segmentation")
    if extra_handler is not None:
        log.addHandler(extra_handler)
    try:
        log.info("Log file: %s", path)
        yield
    except KeyboardInterrupt:
        log.warning("Interrupted by user")
        raise
    except Exception:
        log.exception("Job failed")
        raise
    else:
        log.info("Job completed")
    finally:
        for handler in list(log.handlers):
            log.removeHandler(handler)
            handler.close()
