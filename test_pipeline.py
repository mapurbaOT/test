import os
from unittest.mock import patch, MagicMock
from docker.errors import ImageNotFound
from pipeline import app


def main():
    chunk = """
    # Install NGINX 
    To install our custom web server, extract the archive, build the source code using make, and start the service.

    1.install nginx 
    2.create a sample html file for hosting
    3.Start the server.
    4. validate the webpage is up 
    """

    os_target = "ubuntu:22.04"

    initial_state = {
        "chunk": chunk,
        "os_target": os_target,
    }

    # ── Mock LLM ──────────────────────────────────────────────────────────────
    import pipeline

    class MockLLM:
        def __init__(self, *args, **kwargs):
            self.call_count = 0

        def invoke(self, messages):
            self.call_count += 1

            class Response:
                def __init__(self, content):
                    self.content = content

            sys_msg = messages[0].content
            print(f"[MockLLM call {self.call_count}] Handling request for: {sys_msg[:50]}...")

            if "System Architect" in sys_msg:
                return Response("Requires: gcc, libpcre3-dev, zlib1g-dev, make, wget, tar")
            elif "DevOps Automation Engineer" in sys_msg:
                if self.call_count == 2:
                    # First draft — intentionally broken to exercise the retry loop
                    return Response("```bash\n#!/bin/bash\nset -euo pipefail\nmissingcmd\n```")
                else:
                    # Fixed draft after senior-dev analysis
                    return Response(
                        "```bash\n#!/bin/bash\nset -euo pipefail\n"
                        "apt-get update -y\n"
                        "apt-get install -y gcc libpcre3-dev zlib1g-dev make wget tar\n"
                        "echo 'Build complete'\n```"
                    )
            elif "Senior Dev" in sys_msg:
                return Response(
                    "missingcmd is not a real command. "
                    "Replace it with the actual apt-get install commands."
                )
            elif "Publisher" in sys_msg:
                return Response(
                    "# NGINX Custom Build\n\n"
                    "## Context\n"
                    "This script installs NGINX from source on Ubuntu 22.04. "
                    "Prerequisites: gcc, libpcre3-dev, zlib1g-dev, make, wget, tar.\n\n"
                    "## Script\n"
                    "```bash\n#!/bin/bash\nset -euo pipefail\n"
                    "apt-get update -y\n"
                    "apt-get install -y gcc libpcre3-dev zlib1g-dev make wget tar\n"
                    "echo 'Build complete'\n```\n"
                )
            return Response("")

    pipeline.llm = MockLLM()

    # ── Mock Docker ────────────────────────────────────────────────────────────
    # sandbox_node runs the script inside a container.
    # We mock docker.from_env() so tests are self-contained (no Docker daemon needed).
    # First sandbox call (broken script with missingcmd) → exit 1 with stderr.
    # Second sandbox call (fixed script) → exit 0.

    mock_docker_client = MagicMock()
    # Simulate image not cached locally; pull succeeds silently.
    mock_docker_client.images.get.side_effect = ImageNotFound(os_target)
    mock_docker_client.images.pull.return_value = MagicMock()

    def mock_containers_run(**kwargs):
        volumes = kwargs.get("volumes", {})
        script_path = list(volumes.keys())[0]
        with open(script_path) as fh:
            content = fh.read()
        container = MagicMock()
        if "missingcmd" in content:
            container.wait.return_value = {"StatusCode": 1}
            container.logs.return_value = (
                b"/script.sh: line 3: missingcmd: command not found\n"
            )
        else:
            container.wait.return_value = {"StatusCode": 0}
            container.logs.return_value = b"Build complete\n"
        return container

    mock_docker_client.containers.run.side_effect = mock_containers_run

    # ── Run pipeline ──────────────────────────────────────────────────────────
    print("Running pipeline...")
    with patch("docker.from_env", return_value=mock_docker_client):
        result = app.invoke(initial_state)

    print("\n--- Final Markdown Output ---")
    print(result.get("final_output", "No final output generated."))


if __name__ == "__main__":
    main()
