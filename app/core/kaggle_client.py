"""Kaggle API client wrapper for AAAO Swarm AI.

Handles authentication and kernel lifecycle operations against the Kaggle public API.
Credentials come from KAGGLE_USERNAME / KAGGLE_KEY env vars or a kaggle.json file.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

logger = logging.getLogger("aaao.kaggle_client")


class KaggleClientError(Exception):
    """Raised when a Kaggle API operation fails."""


class KaggleClient:
    """Thin wrapper around the Kaggle public API for kernel management."""

    BASE_URL = "https://www.kaggle.com/api/v1"

    def __init__(
        self,
        username: Optional[str] = None,
        key: Optional[str] = None,
        kaggle_json_path: Optional[str] = None,
    ) -> None:
        self.username = username or os.getenv("KAGGLE_USERNAME", "")
        self.key = key or os.getenv("KAGGLE_KEY", "")
        self.kaggle_json_path = kaggle_json_path or os.getenv(
            "KAGGLE_JSON_PATH", str(Path.home() / ".kaggle" / "kaggle.json")
        )
        self.session = requests.Session()
        self._authenticated = False

    # ------------------------------------------------------------------ auth

    def authenticate(self) -> None:
        """Load credentials and verify they work against the Kaggle API."""
        if not self.username or not self.key:
            self._load_from_kaggle_json()

        if not self.username or not self.key:
            raise KaggleClientError(
                "Kaggle credentials not found. Set KAGGLE_USERNAME/KAGGLE_KEY "
                "or place kaggle.json at ~/.kaggle/kaggle.json"
            )

        self.session.auth = (self.username, self.key)
        # Verify credentials by listing kernels (lightweight call)
        try:
            self.list_kernels(page_size=1)
            self._authenticated = True
            logger.info("Kaggle authentication successful for user %s", self.username)
        except requests.RequestException as exc:
            raise KaggleClientError(f"Kaggle authentication failed: {exc}") from exc

    def _load_from_kaggle_json(self) -> None:
        path = Path(self.kaggle_json_path)
        if path.exists():
            try:
                data = json.loads(path.read_text())
                self.username = data.get("username", self.username)
                self.key = data.get("key", self.key)
            except (json.JSONDecodeError, OSError) as exc:
                logger.warning("Failed to read kaggle.json: %s", exc)

    # ------------------------------------------------------------------ kernels

    def list_kernels(self, page: int = 1, page_size: int = 20) -> List[Dict[str, Any]]:
        """List kernels owned by the authenticated user."""
        self._require_auth()
        url = f"{self.BASE_URL}/kernels/list"
        params = {"page": page, "pageSize": page_size}
        resp = self.session.get(url, params=params, timeout=30)
        resp.raise_for_status()
        return resp.json()

    def create_kernel(
        self,
        kernel_id: str,
        hardware_type: str = "cpu",
        internet_enabled: bool = True,
        docker_image: str = "python:3.11-slim",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Spin a new Kaggle kernel/session.

        Note: Kaggle's public API surface for kernel creation is limited.
        This method prepares the kernel request payload; the actual provisioning
        may require the Kaggle CLI or kernel gateway depending on endpoint availability.
        """
        self._require_auth()
        url = f"{self.BASE_URL}/kernels/create"
        payload: Dict[str, Any] = {
            "id": kernel_id,
            "kernelType": "notebook",
            "language": "python",
            "categoryIds": ["machine-learning"],
            "enableInternet": internet_enabled,
            "enableGpu": hardware_type == "gpu",
            "enableTpu": hardware_type == "tpu",
            "dockerImage": docker_image,
            "metadata": metadata or {},
        }
        resp = self.session.post(url, json=payload, timeout=60)
        resp.raise_for_status()
        return resp.json()

    def get_kernel_status(self, kernel_id: str) -> Dict[str, Any]:
        """Poll the current state of a kernel."""
        self._require_auth()
        url = f"{self.BASE_URL}/kernels/status/{kernel_id}"
        resp = self.session.get(url, timeout=30)
        resp.raise_for_status()
        return resp.json()

    def get_kernel_remaining_time(self, kernel_id: str) -> int:
        """Return seconds until kernel expiry (Kaggle CPU kernels typically expire after 9h)."""
        status = self.get_kernel_status(kernel_id)
        remaining = status.get("totalDurationSeconds") or status.get("remainingSeconds")
        if remaining is None:
            # Fallback: assume 9-hour CPU expiry minus elapsed
            elapsed = status.get("elapsedSeconds", 0)
            remaining = max(0, 9 * 3600 - elapsed)
        return int(remaining)

    def terminate_kernel(self, kernel_id: str) -> Dict[str, Any]:
        """Drop / kill a kernel session."""
        self._require_auth()
        url = f"{self.BASE_URL}/kernels/terminate/{kernel_id}"
        resp = self.session.post(url, timeout=30)
        resp.raise_for_status()
        return resp.json()

    def push_kernel_code(self, kernel_id: str, script_path: str) -> Dict[str, Any]:
        """Push a bootstrap script (e.g. setup_kernel.sh) to the kernel."""
        self._require_auth()
        path = Path(script_path)
        if not path.exists():
            raise KaggleClientError(f"Script not found: {script_path}")
        content = path.read_text()
        url = f"{self.BASE_URL}/kernels/push/{kernel_id}"
        resp = self.session.post(url, json={"code": content}, timeout=60)
        resp.raise_for_status()
        return resp.json()

    def pull_kernel_output(self, kernel_id: str) -> str:
        """Retrieve logs / output from a kernel."""
        self._require_auth()
        url = f"{self.BASE_URL}/kernels/output/{kernel_id}"
        resp = self.session.get(url, timeout=30)
        resp.raise_for_status()
        return resp.text

    # ------------------------------------------------------------------ internals

    def _require_auth(self) -> None:
        if not self._authenticated:
            self.authenticate()

    @property
    def session_expiry_hours(self) -> int:
        return int(os.getenv("SESSION_EXPIRY_HOURS", "9"))