"""Tell the team (GitHub issue) and request an extra training run (workflow dispatch)."""
import os

import requests

REPO = os.getenv("GITHUB_REPOSITORY", "MS26000/agentweather")


def _headers():
    return {"Authorization": f"Bearer {os.getenv('GITHUB_TOKEN')}",
            "Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}


def open_issue(title, body):
    r = requests.post(f"https://api.github.com/repos/{REPO}/issues", headers=_headers(),
                      json={"title": title, "body": body}, timeout=30)
    return r.status_code == 201, r.status_code


def request_training():
    r = requests.post(
        f"https://api.github.com/repos/{REPO}/actions/workflows/train.yml/dispatches",
        headers=_headers(), json={"ref": "main"}, timeout=30)
    return r.status_code == 204, r.status_code