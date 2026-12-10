"""Enable the matched epoch-20 endpoint while preserving earlier evaluation provenance."""

from unittest.mock import patch

import run_lwpd_backend_checkpoints as checkpoints


if __name__ == "__main__":
    # Only the allowed endpoint changes. The pilot recipe and the exact source
    # files recorded by the completed evaluations remain usable.
    with patch.object(checkpoints, "CHECKPOINT_EPOCHS", (*checkpoints.CHECKPOINT_EPOCHS, 20)):
        checkpoints.main()
